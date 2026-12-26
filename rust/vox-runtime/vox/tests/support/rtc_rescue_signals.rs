//! Reads signaling events from real data channels and applies them to a test peer.

use futures_util::Stream;
use serde_json::Value;
use tokio_stream::StreamExt;
use webrtc::{
    data_channel::{DataChannel, DataChannelEvent},
    peer_connection::{PeerConnection, RTCSessionDescription},
};

use super::rtc_rescue_network::{Network, Side};

pub(super) fn data_signals(channel: &dyn DataChannel) -> impl Stream<Item = Value> + '_ {
    async_stream::stream! {
        while let Some(event) = channel.poll().await {
            if let DataChannelEvent::OnMessage(message) = event {
                yield serde_json::from_slice(&message.data).unwrap();
            }
        }
    }
}

pub(super) struct Signaling<'a> {
    pub(super) peer: &'a dyn PeerConnection,
    pub(super) network: &'a Network,
}

impl Signaling<'_> {
    pub(super) async fn wait_for(&self, signals: impl Stream<Item = Value>, expected: &str) {
        let mut signals = std::pin::pin!(signals);
        while let Some(frame) = signals.next().await {
            self.apply(&frame).await;
            if frame["event"] == expected {
                return;
            }
        }
        panic!("the signaling channel closed before {expected}");
    }

    pub(super) async fn apply(&self, message: &Value) {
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
            Some("error" | "rtc.signaling_error" | "rtc.session.closed") => {
                panic!("negotiation failed: {message}")
            }
            _ => (),
        }
    }
}
