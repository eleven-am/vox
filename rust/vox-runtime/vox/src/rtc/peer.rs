//! The server side of one WebRTC peer connection: answering the browser's
//! offer with Opus audio, and adding its trickled ICE candidates.

mod events;
#[cfg(test)]
mod tests;

use std::{
    net::SocketAddr,
    sync::{Arc, Mutex},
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
use uuid::Uuid;
use webrtc::{
    media_stream::track_local::{static_rtp::TrackLocalStaticRTP, TrackLocal},
    peer_connection::{
        register_default_interceptors, MediaEngine, PeerConnection, PeerConnectionBuilder,
        RTCBundlePolicy, RTCConfigurationBuilder, RTCIceCandidateInit, RTCIceServer,
        RTCSessionDescription, Registry, SettingEngineBuilder,
    },
};

use self::events::Handler;
pub(super) use self::events::PeerEvent;
use super::{bundle::BundleTransport, media::RATE};
use crate::{conversation::Error, grpc::wire};

/// Where the server peer listens and whether its negotiation failures are
/// logged with their WebRTC error kind.
#[derive(Clone, Copy)]
pub(super) struct Network {
    pub(super) udp: SocketAddr,
    pub(super) trace_negotiation: bool,
}

impl Network {
    /// The [`Error::Unavailable`] for a failed peer operation at `stage`,
    /// logging the error kind when negotiation tracing is on.
    fn failure(self, stage: &'static str, error: webrtc::error::Error) -> Error {
        if self.trace_negotiation {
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
        Error::Unavailable("RTC peer operation failed".into())
    }
}

/// An answered peer connection and the assistant audio track it sends.
pub(super) struct Peer {
    connection: Arc<dyn PeerConnection>,
    output: Arc<TrackLocalStaticRTP>,
    pub(super) ssrc: u32,
    pub(super) payload_type: u8,
    pub(super) generation: Option<u64>,
    bundle_transport: Option<BundleTransport>,
    event_generation: Arc<Mutex<Option<u64>>>,
}

impl Peer {
    /// Answers the browser's `offer` for negotiation `generation`, reporting
    /// the peer's events to `events`. Fails with [`Error::Invalid`] for an
    /// unusable offer and [`Error::Unavailable`] when the peer cannot be set up.
    pub(super) async fn answer(
        offer: wire::RtcSessionDescription,
        generation: Option<u64>,
        ice: Vec<wire::RtcIceServer>,
        network: Network,
        events: mpsc::Sender<PeerEvent>,
    ) -> Result<(Self, wire::RtcSessionDescription), Error> {
        if offer.r#type != "offer" || offer.sdp.is_empty() || offer.sdp.len() > 64 * 1024 {
            return Err(Error::Invalid("RTC requires a bounded SDP offer".into()));
        }
        let offer = RTCSessionDescription::offer(offer.sdp)
            .map_err(|_| Error::Invalid("Invalid RTC SDP offer".into()))?;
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
            .map_err(|error| network.failure("register_opus", error))?;
        let interceptors = register_default_interceptors(Registry::new(), &mut engine)
            .map_err(|error| network.failure("register_interceptors", error))?;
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
        let handler = Handler::new(events, generation);
        let event_generation = handler.negotiation_generation();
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
                .with_udp_addrs(vec![network.udp])
                .build()
                .await
                .map_err(|error| network.failure("build_peer", error))?,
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
            event_generation,
        };
        let accepted = tokio::time::timeout(Duration::from_secs(2), peer.accept(offer, network))
            .await
            .unwrap_or_else(|_| Err(Error::Deadline("RTC negotiation timed out".into())));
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
        network: Network,
    ) -> Result<(wire::RtcSessionDescription, u8), Error> {
        self.connection
            .set_remote_description(offer)
            .await
            .map_err(|error| network.failure("set_remote_description", error))?;
        let sender = self
            .connection
            .add_track(self.output.clone() as Arc<dyn TrackLocal>)
            .await
            .map_err(|error| network.failure("add_output_track", error))?;
        let answer = self
            .connection
            .create_answer(None)
            .await
            .map_err(|error| network.failure("create_answer", error))?;
        if let Some(transport) = &self.bundle_transport {
            transport.verify_answer(&answer)?;
        }
        self.connection
            .set_local_description(answer.clone())
            .await
            .map_err(|error| network.failure("set_local_description", error))?;
        let parameters = sender
            .get_parameters()
            .await
            .map_err(|error| network.failure("get_sender_parameters", error))?;
        let payload_type = parameters
            .rtp_parameters
            .codecs
            .into_iter()
            .find(|codec| codec.rtp_codec.mime_type.eq_ignore_ascii_case("audio/opus"))
            .ok_or_else(|| Error::Invalid("RTC offer must negotiate Opus audio".into()))?
            .payload_type;
        Ok((
            wire::RtcSessionDescription {
                r#type: "answer".into(),
                sdp: answer.sdp,
            },
            payload_type,
        ))
    }

    /// Answers a new offer on this peer so its current data channel can carry the reply.
    pub(super) async fn reoffer(
        &mut self,
        offer: wire::RtcSessionDescription,
        generation: Option<u64>,
        network: Network,
    ) -> Result<wire::RtcSessionDescription, Error> {
        if offer.r#type != "offer" || offer.sdp.is_empty() || offer.sdp.len() > 64 * 1024 {
            return Err(Error::Invalid("RTC requires a bounded SDP offer".into()));
        }
        let offer = RTCSessionDescription::offer(offer.sdp)
            .map_err(|_| Error::Invalid("Invalid RTC SDP offer".into()))?;
        let (offer, bundle_transport) = BundleTransport::remote_offer(offer)?;
        self.set_event_generation(generation);
        let result = tokio::time::timeout(Duration::from_secs(2), async {
            self.connection
                .set_remote_description(offer)
                .await
                .map_err(|error| network.failure("set_remote_description", error))?;
            let answer = self
                .connection
                .create_answer(None)
                .await
                .map_err(|error| network.failure("create_answer", error))?;
            if let Some(transport) = &bundle_transport {
                transport.verify_answer(&answer)?;
            }
            self.connection
                .set_local_description(answer.clone())
                .await
                .map_err(|error| network.failure("set_local_description", error))?;
            Ok::<_, Error>(answer)
        })
        .await
        .unwrap_or_else(|_| Err(Error::Deadline("RTC negotiation timed out".into())));
        match result {
            Ok(answer) => {
                self.generation = generation;
                self.bundle_transport = bundle_transport;
                Ok(wire::RtcSessionDescription {
                    r#type: "answer".into(),
                    sdp: answer.sdp,
                })
            }
            Err(error) => {
                self.set_event_generation(self.generation);
                Err(error)
            }
        }
    }

    fn set_event_generation(&self, generation: Option<u64>) {
        *self
            .event_generation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = generation;
    }

    /// Adds a remote ICE candidate; candidates for a transport the BUNDLE
    /// answer dropped are ignored, as is the end-of-candidates marker.
    pub(super) async fn add_candidate(
        &self,
        candidate: Option<RTCIceCandidateInit>,
    ) -> Result<(), Error> {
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
                .map_err(|_| Error::Invalid("Invalid remote RTC ICE candidate".into())),
            None => Ok(()),
        }
    }

    /// The track that carries assistant audio to the browser.
    pub(super) fn output(&self) -> Arc<TrackLocalStaticRTP> {
        self.output.clone()
    }

    /// Closes the peer connection.
    pub(super) async fn close(&self) {
        let _ = self.connection.close().await;
    }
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
