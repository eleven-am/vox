//! The server side of one WebRTC peer connection: answering the browser's
//! offer with Opus audio, and adding its trickled ICE candidates.

mod events;
mod negotiation;
#[cfg(test)]
mod tests;

use std::{
    net::SocketAddr,
    sync::{Arc, Mutex},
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
    media_stream::track_local::static_rtp::TrackLocalStaticRTP,
    peer_connection::{
        register_default_interceptors, MediaEngine, PeerConnection, PeerConnectionBuilder,
        RTCBundlePolicy, RTCConfigurationBuilder, RTCIceCandidateInit, RTCIceServer, Registry,
        SettingEngineBuilder,
    },
};

pub(super) use self::events::PeerEvent;
use self::{
    events::Handler,
    negotiation::{parse_offer, timed_negotiation},
};
use super::{bundle::BundleTransport, media::RATE};
use crate::{conversation::Error, grpc::wire};

const OPUS_MIME: &str = "audio/opus";
const OPUS_PAYLOAD_TYPE: u8 = 111;
const MAX_DATA_SEND_BUFFER: usize = 256 * 1024;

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

/// The server resources for answering one peer's initial offer.
pub(super) struct PeerSetup {
    /// Negotiation generation correlated with this peer's callbacks.
    pub(super) generation: Option<u64>,
    /// STUN and TURN servers for the authenticated call.
    pub(super) ice: Vec<wire::RtcIceServer>,
    /// Where the peer listens and how negotiation errors are logged.
    pub(super) network: Network,
    /// Where the peer delivers ICE, media, and data channel callbacks.
    pub(super) events: mpsc::Sender<PeerEvent>,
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
    /// Answers an initial offer and starts reporting callbacks for that negotiation.
    pub(super) async fn answer(
        offer: wire::RtcSessionDescription,
        setup: PeerSetup,
    ) -> Result<(Self, wire::RtcSessionDescription), Error> {
        let (offer, bundle_transport) = parse_offer(offer)?;
        let network = setup.network;
        let mut peer = Self::build(setup, bundle_transport).await?;
        let accepted = timed_negotiation(peer.accept(offer, network)).await;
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

    async fn build(
        setup: PeerSetup,
        bundle_transport: Option<BundleTransport>,
    ) -> Result<Self, Error> {
        let PeerSetup {
            generation,
            ice,
            network,
            events,
        } = setup;
        let (engine, interceptors) = opus_engine(network)?;
        let handler = Handler::new(events, generation);
        let event_generation = handler.negotiation_generation();
        let transport = SettingEngineBuilder::new()
            .with_answering_dtls_role(RTCDtlsRole::Server)
            .build();
        let connection: Arc<dyn PeerConnection> = Arc::new(
            PeerConnectionBuilder::new()
                .with_configuration(
                    RTCConfigurationBuilder::new()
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
                        .build(),
                )
                .with_setting_engine(transport)
                .with_media_engine(engine)
                .with_interceptor_registry(interceptors)
                .with_handler(Arc::new(handler))
                .with_data_channel_send_buffer_limit(MAX_DATA_SEND_BUFFER)
                .with_udp_addrs(vec![network.udp])
                .build()
                .await
                .map_err(|error| network.failure("build_peer", error))?,
        );
        let ssrc = Uuid::new_v4().as_u128() as u32;
        Ok(Self {
            connection,
            output: assistant_track(ssrc),
            ssrc,
            payload_type: OPUS_PAYLOAD_TYPE,
            generation,
            bundle_transport,
            event_generation,
        })
    }

    #[cfg(test)]
    pub(in crate::rtc) async fn idle_for_test(
        events: mpsc::Sender<PeerEvent>,
        generation: u64,
    ) -> Self {
        Self::build(
            PeerSetup {
                generation: Some(generation),
                ice: Vec::new(),
                network: Network {
                    udp: SocketAddr::from((std::net::Ipv4Addr::LOCALHOST, 0)),
                    trace_negotiation: false,
                },
                events,
            },
            None,
        )
        .await
        .unwrap()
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

fn opus_engine(network: Network) -> Result<(MediaEngine, Registry), Error> {
    let mut engine = MediaEngine::default();
    engine
        .register_codec(
            RTCRtpCodecParameters {
                rtp_codec: opus(),
                payload_type: OPUS_PAYLOAD_TYPE,
            },
            RtpCodecKind::Audio,
        )
        .map_err(|error| network.failure("register_opus", error))?;
    let interceptors = register_default_interceptors(Registry::new(), &mut engine)
        .map_err(|error| network.failure("register_interceptors", error))?;
    Ok((engine, interceptors))
}

fn assistant_track(ssrc: u32) -> Arc<TrackLocalStaticRTP> {
    Arc::new(TrackLocalStaticRTP::new(MediaStreamTrack::new(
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
    )))
}

fn opus() -> RTCRtpCodec {
    RTCRtpCodec {
        mime_type: OPUS_MIME.into(),
        clock_rate: RATE,
        channels: 2,
        sdp_fmtp_line: "minptime=10;useinbandfec=1".into(),
        ..Default::default()
    }
}
