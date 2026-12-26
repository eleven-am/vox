//! A real WebRTC test peer that counts decoded Opus frames behind a UDP relay.

use super::{
    rtc_rescue_audio::{self, AudioProgress},
    rtc_rescue_network::{Network, Side},
    rtc_rescue_server::Socket,
    rtc_rescue_wire::{control_frame, socket_frame},
};
use futures_util::SinkExt;
use rtc::{
    media_stream::MediaStreamTrack,
    peer_connection::configuration::RTCOfferOptions,
    rtp_transceiver::rtp_sender::{
        RTCRtpCodec, RTCRtpCodecParameters, RTCRtpEncodingParameters, RtpCodecKind,
    },
};
use serde_json::{json, Value};
use std::{
    net::{Ipv4Addr, SocketAddr},
    sync::Arc,
    time::Duration,
};
use tokio::{
    sync::{mpsc, watch},
    time::timeout,
};
use tokio_stream::StreamExt;
use tokio_tungstenite::tungstenite::Message;
use webrtc::{
    data_channel::{DataChannel, DataChannelEvent},
    media_stream::{track_local::static_rtp::TrackLocalStaticRTP, track_remote::TrackRemote},
    peer_connection::{
        MediaEngine, PeerConnection, PeerConnectionBuilder, PeerConnectionEventHandler,
        RTCIceCandidateInit, RTCPeerConnectionIceEvent, RTCSessionDescription,
    },
};

use vox::rtc::CONTROL_LABEL;

const NEGOTIATION_DEADLINE: Duration = Duration::from_secs(12);

struct Receiver {
    candidates: mpsc::Sender<RTCIceCandidateInit>,
    audio: watch::Sender<AudioProgress>,
}

#[async_trait::async_trait]
impl PeerConnectionEventHandler for Receiver {
    async fn on_ice_candidate(&self, event: RTCPeerConnectionIceEvent) {
        let mut candidate = event.candidate.to_json().unwrap();
        candidate.sdp_mid = None;
        candidate.sdp_mline_index = Some(0);
        let _ = self.candidates.send(candidate).await;
    }

    async fn on_track(&self, track: Arc<dyn TrackRemote>) {
        tokio::spawn(rtc_rescue_audio::decode(track, self.audio.clone()));
    }
}

pub(super) struct Browser {
    peer: Box<dyn PeerConnection>,
    data: Arc<dyn DataChannel>,
    audio: watch::Receiver<AudioProgress>,
    local_candidates: mpsc::Receiver<RTCIceCandidateInit>,
    network: Network,
}

impl Browser {
    pub(super) async fn new() -> Self {
        let (progress, audio) = watch::channel(AudioProgress::default());
        let (candidates, local) = mpsc::channel(64);
        let handler = Receiver {
            candidates,
            audio: progress,
        };
        let mut media = MediaEngine::default();
        let codec = RTCRtpCodec {
            mime_type: "audio/opus".into(),
            clock_rate: 48_000,
            channels: 2,
            sdp_fmtp_line: "minptime=10;useinbandfec=1".into(),
            ..Default::default()
        };
        media
            .register_codec(
                RTCRtpCodecParameters {
                    rtp_codec: codec.clone(),
                    payload_type: 109,
                },
                RtpCodecKind::Audio,
            )
            .unwrap();
        let peer = PeerConnectionBuilder::new()
            .with_udp_addrs(vec![SocketAddr::from((Ipv4Addr::LOCALHOST, 0))])
            .with_media_engine(media)
            .with_handler(Arc::new(handler))
            .build()
            .await
            .unwrap();
        let data = peer.create_data_channel(CONTROL_LABEL, None).await.unwrap();
        let track = Arc::new(TrackLocalStaticRTP::new(MediaStreamTrack::new(
            "browser".into(),
            "mic".into(),
            "mic".into(),
            RtpCodecKind::Audio,
            vec![RTCRtpEncodingParameters {
                codec,
                ..Default::default()
            }],
        )));
        peer.add_track(track).await.unwrap();
        Self {
            peer: Box::new(peer),
            data,
            audio,
            local_candidates: local,
            network: Network::start().await,
        }
    }

    pub(super) fn set_network_paused(&self, paused: bool) {
        self.network.set_paused(paused);
    }

    pub(super) async fn close(&self) {
        let _ = self.peer.close().await;
    }

    pub(super) async fn hang_up(&self) {
        self.data
            .send_text(&control_frame("rtc.close", json!({})))
            .await
            .unwrap();
    }

    pub(super) async fn close_control(&self) {
        self.data.close().await.unwrap();
    }

    pub(super) async fn reopen_control(&mut self) {
        self.data = self
            .peer
            .create_data_channel(CONTROL_LABEL, None)
            .await
            .unwrap();
    }

    async fn offer(&self, restart: bool) -> RTCSessionDescription {
        let options = RTCOfferOptions {
            ice_restart: restart,
        };
        let offer = self.peer.create_offer(Some(options)).await.unwrap();
        self.peer
            .set_local_description(offer.clone())
            .await
            .unwrap();
        offer
    }

    pub(super) async fn negotiate_socket(&mut self, mut socket: Socket, id: &str, generation: u64) {
        let restart = generation > 1;
        let offer = self.offer(restart).await;
        send(
            &mut socket,
            id,
            "rtc.offer",
            json!({"sdp": self.network.rewrite_sdp(Side::Browser, &offer.sdp), "restart": restart, "generation": generation}),
        )
        .await;
        timeout(NEGOTIATION_DEADLINE, async {
            loop {
                tokio::select! {
                    Some(mut candidate) = self.local_candidates.recv() => {
                        self.network.rewrite(Side::Browser, &mut candidate);
                        send(&mut socket, id, "rtc.ice_candidate", json!({"candidate":candidate, "generation":generation})).await;
                    }
                    frame = socket.next() => match frame {
                        Some(Ok(Message::Close(_))) => break,
                        Some(Ok(Message::Text(text))) => { self.signal(&serde_json::from_str(&text).unwrap()).await; }
                        None => panic!("setup socket ended without a close frame"),
                        _ => (),
                    }
                }
            }
            while let Some(event) = self.data.poll().await {
                if let DataChannelEvent::OnMessage(message) = event {
                    if self.signal(&serde_json::from_slice(&message.data).unwrap()).await { return; }
                }
            }
            panic!("the data channel closed before Vox handed off control");
        }).await.expect("RTC socket did not hand off to the data channel");
    }

    pub(super) async fn stage_replacement(&self, generation: u64) -> Self {
        let replacement = Self::new().await;
        replacement.set_network_paused(true);
        let offer = replacement.offer(false).await;
        self.data
            .send_text(&control_frame(
                "rtc.offer",
                json!({
                    "sdp": replacement.network.rewrite_sdp(Side::Browser, &offer.sdp),
                    "restart": true, "generation": generation,
                }),
            ))
            .await
            .unwrap();
        timeout(NEGOTIATION_DEADLINE, async {
            while let Some(event) = self.data.poll().await {
                if let DataChannelEvent::OnMessage(message) = event {
                    let frame: Value = serde_json::from_slice(&message.data).unwrap();
                    let answered = frame["event"] == "rtc.answer";
                    replacement.signal(&frame).await;
                    if answered {
                        return;
                    }
                }
            }
            panic!("the old peer closed before receiving the replacement answer");
        })
        .await
        .expect("Vox did not answer the replacement offer");
        replacement
    }

    pub(super) async fn finish_replacement(&self, replacement: &mut Self, generation: u64) {
        replacement.set_network_paused(false);
        timeout(NEGOTIATION_DEADLINE, async {
            loop {
                tokio::select! {
                    Some(mut candidate) = replacement.local_candidates.recv() => {
                        replacement.network.rewrite(Side::Browser, &mut candidate);
                        self.data.send_text(&control_frame("rtc.ice_candidate", json!({
                            "candidate": candidate, "generation": generation,
                        }))).await.unwrap();
                    }
                    Some(event) = self.data.poll() => {
                        if let DataChannelEvent::OnMessage(message) = event {
                            replacement.signal(&serde_json::from_slice(&message.data).unwrap()).await;
                        }
                    }
                    Some(event) = replacement.data.poll() => {
                        if let DataChannelEvent::OnMessage(message) = event {
                            if replacement.signal(&serde_json::from_slice(&message.data).unwrap()).await { return; }
                        }
                    }
                }
            }
        }).await.expect("the replacement did not become ready while the old data channel was live");
    }

    async fn signal(&self, message: &Value) -> bool {
        let payload = &message["payload"];
        match message["event"].as_str() {
            Some("rtc.answer") => self
                .peer
                .set_remote_description(
                    RTCSessionDescription::answer(
                        self.network
                            .rewrite_sdp(Side::Server, payload["answer"]["sdp"].as_str().unwrap()),
                    )
                    .unwrap(),
                )
                .await
                .unwrap(),
            Some("rtc.ice_candidate") if payload["candidate"].is_object() => {
                let mut candidate = serde_json::from_value(payload["candidate"].clone()).unwrap();
                self.network.rewrite(Side::Server, &mut candidate);
                self.peer.add_ice_candidate(candidate).await.unwrap();
            }
            Some("rtc.control.ready") => return true,
            Some("error" | "rtc.signaling_error" | "rtc.session.closed") => {
                panic!("negotiation failed: {message}")
            }
            _ => (),
        }
        false
    }

    pub(super) async fn verify_audio(&self, step: &str) {
        AudioProgress::verify_audio(self.audio.clone(), step).await;
    }

    pub(super) async fn verify_stopped(&self, step: &str) {
        AudioProgress::verify_stopped(self.audio.clone(), step).await;
    }
}

async fn send(socket: &mut Socket, id: &str, event: &str, payload: Value) {
    socket
        .send(socket_frame(id, "BROADCAST", event, payload))
        .await
        .unwrap();
}
