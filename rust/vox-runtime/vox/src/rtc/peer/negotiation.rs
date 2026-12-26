//! Validates incoming offers and applies the same answer steps to each negotiation.

use std::{sync::Arc, time::Duration};

use webrtc::{media_stream::track_local::TrackLocal, peer_connection::RTCSessionDescription};

use super::{BundleTransport, Network, Peer};
use crate::{conversation::Error, grpc::wire};

const MAX_OFFER_BYTES: usize = 64 * 1024;
const NEGOTIATION_TIMEOUT: Duration = Duration::from_secs(2);

impl Peer {
    pub(super) async fn accept(
        &self,
        offer: RTCSessionDescription,
        network: Network,
    ) -> Result<(wire::RtcSessionDescription, u8), Error> {
        self.set_offer(offer, network).await?;
        let sender = self
            .connection
            .add_track(self.output.clone() as Arc<dyn TrackLocal>)
            .await
            .map_err(|error| network.failure("add_output_track", error))?;
        let answer = self
            .finish_answer(self.bundle_transport.as_ref(), network)
            .await?;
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
    pub(in crate::rtc) async fn reoffer(
        &mut self,
        offer: wire::RtcSessionDescription,
        generation: Option<u64>,
        network: Network,
    ) -> Result<wire::RtcSessionDescription, Error> {
        let (offer, bundle_transport) = parse_offer(offer)?;
        self.set_event_generation(generation);
        let result = timed_negotiation(async {
            self.set_offer(offer, network).await?;
            self.finish_answer(bundle_transport.as_ref(), network).await
        })
        .await;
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

    async fn set_offer(&self, offer: RTCSessionDescription, network: Network) -> Result<(), Error> {
        self.connection
            .set_remote_description(offer)
            .await
            .map_err(|error| network.failure("set_remote_description", error))
    }

    async fn finish_answer(
        &self,
        bundle: Option<&BundleTransport>,
        network: Network,
    ) -> Result<RTCSessionDescription, Error> {
        let answer = self
            .connection
            .create_answer(None)
            .await
            .map_err(|error| network.failure("create_answer", error))?;
        if let Some(bundle) = bundle {
            bundle.verify_answer(&answer)?;
        }
        self.connection
            .set_local_description(answer.clone())
            .await
            .map_err(|error| network.failure("set_local_description", error))?;
        Ok(answer)
    }

    fn set_event_generation(&self, generation: Option<u64>) {
        *self
            .event_generation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = generation;
    }
}

pub(super) fn parse_offer(
    offer: wire::RtcSessionDescription,
) -> Result<(RTCSessionDescription, Option<BundleTransport>), Error> {
    if offer.r#type != "offer" || offer.sdp.is_empty() || offer.sdp.len() > MAX_OFFER_BYTES {
        return Err(Error::Invalid("RTC requires a bounded SDP offer".into()));
    }
    let offer = RTCSessionDescription::offer(offer.sdp)
        .map_err(|_| Error::Invalid("Invalid RTC SDP offer".into()))?;
    BundleTransport::remote_offer(offer)
}

pub(super) async fn timed_negotiation<T>(
    step: impl std::future::Future<Output = Result<T, Error>>,
) -> Result<T, Error> {
    tokio::time::timeout(NEGOTIATION_TIMEOUT, step)
        .await
        .map_err(|_| Error::Deadline("RTC negotiation timed out".into()))?
}
