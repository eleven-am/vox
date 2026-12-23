use std::{
    net::SocketAddr,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

use rtc::{
    media_stream::MediaStreamTrack,
    peer_connection::transport::RTCDtlsRole,
    rtp_transceiver::rtp_sender::{
        RTCRtpCodec, RTCRtpCodecParameters, RTCRtpCodingParameters, RTCRtpEncodingParameters,
        RtpCodecKind,
    },
};
use tokio::sync::mpsc;
use tonic::Status;
use uuid::Uuid;
use webrtc::{
    data_channel::DataChannel,
    media_stream::{
        track_local::{static_rtp::TrackLocalStaticRTP, TrackLocal},
        track_remote::TrackRemote,
        Track,
    },
    peer_connection::{
        register_default_interceptors, MediaEngine, PeerConnection, PeerConnectionBuilder,
        PeerConnectionEventHandler, RTCBundlePolicy, RTCConfigurationBuilder, RTCIceCandidateInit,
        RTCIceConnectionState, RTCIceGatheringState, RTCIceServer, RTCPeerConnectionIceEvent,
        RTCPeerConnectionState, RTCSessionDescription, Registry, SettingEngineBuilder,
    },
};

use super::{bundle::BundleTransport, media::RATE};
use crate::grpc::wire;

pub(super) enum PeerEvent {
    Candidate {
        generation: Option<u64>,
        candidate: Option<RTCIceCandidateInit>,
    },
    Track {
        generation: Option<u64>,
        track: Arc<dyn TrackRemote>,
    },
    Data {
        generation: Option<u64>,
        channel: Arc<dyn DataChannel>,
    },
    Connected {
        generation: Option<u64>,
    },
    State {
        event: &'static str,
        state: String,
        generation: Option<u64>,
    },
    Closed {
        generation: Option<u64>,
        reason: &'static str,
    },
}

pub(super) struct Peer {
    connection: Arc<dyn PeerConnection>,
    output: Arc<TrackLocalStaticRTP>,
    pub(super) ssrc: u32,
    pub(super) payload_type: u8,
    pub(super) generation: Option<u64>,
    bundle_transport: Option<BundleTransport>,
}

impl Peer {
    pub(super) async fn answer(
        offer: wire::RtcSessionDescription,
        generation: Option<u64>,
        ice: Vec<wire::RtcIceServer>,
        udp: SocketAddr,
        events: mpsc::Sender<PeerEvent>,
    ) -> Result<(Self, wire::RtcSessionDescription), Status> {
        if offer.r#type != "offer" || offer.sdp.is_empty() || offer.sdp.len() > 64 * 1024 {
            return Err(Status::invalid_argument("RTC requires a bounded SDP offer"));
        }
        let offer = RTCSessionDescription::offer(offer.sdp)
            .map_err(|_| Status::invalid_argument("Invalid RTC SDP offer"))?;
        let (offer, bundle_transport) = BundleTransport::remote_offer(offer)?;
        let mut engine = MediaEngine::default();
        engine
            .register_codec(
                RTCRtpCodecParameters {
                    rtp_codec: opus(),
                    payload_type: 111,
                },
                RtpCodecKind::Audio,
            )
            .map_err(|error| peer_error("register_opus", error))?;
        let interceptors = register_default_interceptors(Registry::new(), &mut engine)
            .map_err(|error| peer_error("register_interceptors", error))?;
        let config = RTCConfigurationBuilder::new()
            .with_bundle_policy(RTCBundlePolicy::MaxBundle)
            .with_ice_servers(
                ice.into_iter()
                    .map(|server| RTCIceServer {
                        urls: server.urls,
                        username: server.username,
                        credential: server.credential,
                    })
                    .collect(),
            )
            .build();
        let handler = Handler {
            events,
            generation,
            overflow: AtomicBool::new(false),
        };
        let transport = SettingEngineBuilder::new()
            .with_answering_dtls_role(RTCDtlsRole::Server)
            .build();
        let connection: Arc<dyn PeerConnection> = Arc::new(
            PeerConnectionBuilder::new()
                .with_configuration(config)
                .with_setting_engine(transport)
                .with_media_engine(engine)
                .with_interceptor_registry(interceptors)
                .with_handler(Arc::new(handler))
                .with_data_channel_send_buffer_limit(256 * 1024)
                .with_udp_addrs(vec![udp])
                .build()
                .await
                .map_err(|error| peer_error("build_peer", error))?,
        );
        let ssrc = Uuid::new_v4().as_u128() as u32;
        let output = Arc::new(TrackLocalStaticRTP::new(MediaStreamTrack::new(
            "vox".into(),
            "assistant".into(),
            "assistant".into(),
            RtpCodecKind::Audio,
            vec![RTCRtpEncodingParameters {
                rtp_coding_parameters: RTCRtpCodingParameters {
                    ssrc: Some(ssrc),
                    ..Default::default()
                },
                codec: opus(),
                ..Default::default()
            }],
        )));
        let mut peer = Self {
            connection,
            output,
            ssrc,
            payload_type: 111,
            generation,
            bundle_transport,
        };
        let accepted = tokio::time::timeout(Duration::from_secs(2), peer.accept(offer))
            .await
            .unwrap_or_else(|_| Err(Status::deadline_exceeded("RTC negotiation timed out")));
        match accepted {
            Ok((answer, payload_type)) => {
                peer.payload_type = payload_type;
                Ok((peer, answer))
            }
            Err(error) => {
                peer.close().await;
                Err(error)
            }
        }
    }

    async fn accept(
        &self,
        offer: RTCSessionDescription,
    ) -> Result<(wire::RtcSessionDescription, u8), Status> {
        self.connection
            .set_remote_description(offer)
            .await
            .map_err(|error| peer_error("set_remote_description", error))?;
        let sender = self
            .connection
            .add_track(self.output.clone() as Arc<dyn TrackLocal>)
            .await
            .map_err(|error| peer_error("add_output_track", error))?;
        let answer = self
            .connection
            .create_answer(None)
            .await
            .map_err(|error| peer_error("create_answer", error))?;
        if let Some(transport) = &self.bundle_transport {
            transport.verify_answer(&answer)?;
        }
        self.connection
            .set_local_description(answer.clone())
            .await
            .map_err(|error| peer_error("set_local_description", error))?;
        let parameters = sender
            .get_parameters()
            .await
            .map_err(|error| peer_error("get_sender_parameters", error))?;
        let payload_type = parameters
            .rtp_parameters
            .codecs
            .into_iter()
            .find(|codec| codec.rtp_codec.mime_type.eq_ignore_ascii_case("audio/opus"))
            .ok_or_else(|| Status::invalid_argument("RTC offer must negotiate Opus audio"))?
            .payload_type;
        Ok((
            wire::RtcSessionDescription {
                r#type: "answer".into(),
                sdp: answer.sdp,
            },
            payload_type,
        ))
    }

    pub(super) async fn add_candidate(
        &self,
        candidate: Option<RTCIceCandidateInit>,
    ) -> Result<(), Status> {
        match candidate {
            Some(candidate)
                if self
                    .bundle_transport
                    .as_ref()
                    .is_some_and(|transport| !transport.accepts_candidate(&candidate)) =>
            {
                Ok(())
            }
            Some(candidate) => self
                .connection
                .add_ice_candidate(candidate)
                .await
                .map_err(|_| Status::invalid_argument("Invalid remote RTC ICE candidate")),
            None => Ok(()),
        }
    }

    pub(super) fn output(&self) -> Arc<TrackLocalStaticRTP> {
        self.output.clone()
    }

    pub(super) async fn close(&self) {
        let _ = self.connection.close().await;
    }
}

struct Handler {
    events: mpsc::Sender<PeerEvent>,
    generation: Option<u64>,
    overflow: AtomicBool,
}

impl Handler {
    fn emit(&self, event: PeerEvent) {
        if self.events.try_send(event).is_err()
            && !self.events.is_closed()
            && !self.overflow.swap(true, Ordering::Relaxed)
        {
            let events = self.events.clone();
            let generation = self.generation;
            tokio::spawn(async move {
                let _ = events
                    .send(PeerEvent::Closed {
                        generation,
                        reason: "rtc_backpressure",
                    })
                    .await;
            });
        }
    }
}

#[async_trait::async_trait]
impl PeerConnectionEventHandler for Handler {
    async fn on_ice_candidate(&self, event: RTCPeerConnectionIceEvent) {
        match event.candidate.to_json() {
            Ok(mut candidate) => {
                candidate.sdp_mid = None;
                candidate.sdp_mline_index = Some(0);
                self.emit(PeerEvent::Candidate {
                    generation: self.generation,
                    candidate: Some(candidate),
                });
            }
            Err(_) => self.emit(PeerEvent::Closed {
                generation: self.generation,
                reason: "signaling_error",
            }),
        }
    }

    async fn on_ice_gathering_state_change(&self, state: RTCIceGatheringState) {
        self.emit(PeerEvent::State {
            event: "rtc.ice_gathering_state",
            state: state.to_string(),
            generation: self.generation,
        });
        if state == RTCIceGatheringState::Complete {
            self.emit(PeerEvent::Candidate {
                generation: self.generation,
                candidate: None,
            });
        }
    }

    async fn on_connection_state_change(&self, state: RTCPeerConnectionState) {
        self.emit(PeerEvent::State {
            event: "rtc.connection_state",
            state: state.to_string(),
            generation: self.generation,
        });
        let reason = match state {
            RTCPeerConnectionState::Failed => "peer_connection_failed",
            RTCPeerConnectionState::Closed => "peer_connection_closed",
            RTCPeerConnectionState::Connected => {
                self.emit(PeerEvent::Connected {
                    generation: self.generation,
                });
                return;
            }
            _ => return,
        };
        self.emit(PeerEvent::Closed {
            generation: self.generation,
            reason,
        });
    }

    async fn on_ice_connection_state_change(&self, state: RTCIceConnectionState) {
        self.emit(PeerEvent::State {
            event: "rtc.ice_connection_state",
            state: state.to_string(),
            generation: self.generation,
        });
    }

    async fn on_track(&self, track: Arc<dyn TrackRemote>) {
        if track.kind().await == RtpCodecKind::Audio {
            self.emit(PeerEvent::Track {
                generation: self.generation,
                track,
            });
        }
    }

    async fn on_data_channel(&self, channel: Arc<dyn DataChannel>) {
        self.emit(PeerEvent::Data {
            generation: self.generation,
            channel,
        });
    }
}

fn peer_error(stage: &'static str, error: webrtc::error::Error) -> Status {
    if std::env::var_os("VOX_RTC_TRACE_NEGOTIATION").is_some_and(|value| value == "1") {
        let debug = format!("{error:?}");
        let kind = debug.split(['(', ' ', '{']).next().unwrap_or_default();
        let kind = if kind.starts_with("Err")
            && kind.len() <= 96
            && kind.bytes().all(|byte| byte.is_ascii_alphanumeric())
        {
            kind
        } else {
            "other"
        };
        tracing::info!("VOX_RTC_NEGOTIATION stage={stage} error_kind={kind}");
    }
    Status::unavailable("RTC peer operation failed")
}

fn opus() -> RTCRtpCodec {
    RTCRtpCodec {
        mime_type: "audio/opus".into(),
        clock_rate: RATE,
        channels: 2,
        sdp_fmtp_line: "minptime=10;useinbandfec=1".into(),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use std::{net::Ipv4Addr, time::Duration};

    use tokio::time::timeout;
    use webrtc::data_channel::DataChannelEvent;

    use super::*;

    #[tokio::test]
    async fn offer_answer_trickle_ice_and_data_channel_round_trip_over_udp() {
        negotiate_audio_and_data_channel(false).await;
    }

    #[tokio::test]
    async fn bundled_offer_with_independent_initial_ice_connects_audio_and_data() {
        negotiate_audio_and_data_channel(true).await;
    }

    async fn negotiate_audio_and_data_channel(independent_ice: bool) {
        timeout(Duration::from_secs(10), async {
            let udp = SocketAddr::from((Ipv4Addr::LOCALHOST, 0));
            let (client_events, mut client_ice) = mpsc::channel(64);
            let mut media = MediaEngine::default();
            media.register_codec(RTCRtpCodecParameters { rtp_codec: opus(), payload_type: 109 }, RtpCodecKind::Audio).unwrap();
            let client = PeerConnectionBuilder::new()
                .with_udp_addrs(vec![udp])
                .with_media_engine(media)
                .with_handler(Arc::new(Handler {
                    events: client_events,
                    generation: Some(1),
                    overflow: AtomicBool::new(false),
                }))
                .build().await.unwrap();
            let data = client.create_data_channel("vox-events", None).await.unwrap();
            let client_track = Arc::new(TrackLocalStaticRTP::new(MediaStreamTrack::new(
                "browser".into(), "mic".into(), "mic".into(), RtpCodecKind::Audio,
                vec![RTCRtpEncodingParameters { codec: opus(), ..Default::default() }],
            )));
            client.add_track(client_track).await.unwrap();
            let offer = client.create_offer(None).await.unwrap();
            client.set_local_description(offer.clone()).await.unwrap();
            let mut description = offer.unmarshal().unwrap();
            if independent_ice {
                let application = description.media_descriptions.iter_mut()
                    .find(|media| media.media_name.media == "application").unwrap();
                for attribute in &mut application.attributes {
                    if attribute.key == "ice-ufrag" {
                        attribute.value = Some("appOnlyUfrag".into());
                    } else if attribute.key == "ice-pwd" {
                        attribute.value = Some("independentDataIcePassword".into());
                    }
                }
            }
            let (server_events, mut callbacks) = mpsc::channel(64);
            let (server, answer) = Peer::answer(wire::RtcSessionDescription {
                r#type: "offer".into(),
                sdp: description.marshal(),
            }, Some(1), Vec::new(), udp, server_events).await.expect("initial BUNDLE offer must receive an answer");
            assert_eq!(server.payload_type, 109);
            assert!(answer.sdp.lines().any(|line| line == "a=setup:passive"));
            client.set_remote_description(RTCSessionDescription::answer(answer.sdp).unwrap()).await.unwrap();
            let channel = loop {
                tokio::select! {
                    Some(event) = client_ice.recv() => if let PeerEvent::Candidate { candidate: Some(candidate), .. } = event {
                        server.add_candidate(Some(candidate)).await.unwrap();
                    },
                    Some(event) = callbacks.recv() => match event {
                        PeerEvent::Candidate { candidate: Some(candidate), .. } => client.add_ice_candidate(candidate).await.unwrap(),
                        PeerEvent::Data { channel, .. } => break channel,
                        PeerEvent::Closed { reason, .. } => panic!("RTC closed before data exchange: {reason}"),
                        _ => (),
                    }
                }
            };
            loop {
                match data.poll().await {
                    Some(DataChannelEvent::OnOpen) => break,
                    Some(DataChannelEvent::OnClose | DataChannelEvent::OnError) | None => panic!("client data did not open"),
                    _ => (),
                }
            }
            data.send_text("browser says hello").await.unwrap();
            assert_channel_text(&channel, b"browser says hello").await;
            channel.send_text("server says hello").await.unwrap();
            assert_channel_text(&data, b"server says hello").await;
            client.close().await.unwrap();
            server.close().await;
        }).await.expect("loopback WebRTC handshake or data transfer timed out");
    }

    async fn assert_channel_text(channel: &Arc<dyn DataChannel>, expected: &[u8]) {
        loop {
            match channel.poll().await {
                Some(DataChannelEvent::OnMessage(msg)) => {
                    assert!(msg.is_string);
                    assert_eq!(&msg.data[..], expected);
                    return;
                }
                Some(DataChannelEvent::OnClose | DataChannelEvent::OnError) | None => {
                    panic!("data channel closed")
                }
                _ => (),
            }
        }
    }
}
