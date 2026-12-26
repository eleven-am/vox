//! Operations the browser session needs from a WebRTC data channel.

use std::sync::Arc;
use webrtc::data_channel::{DataChannel, DataChannelEvent, RTCDataChannelState};

use crate::rtc::CONTROL_LABEL;

#[async_trait::async_trait]
pub(super) trait Transport: Send + Sync {
    async fn close(&self);
    async fn closed(&self) -> bool;
    async fn controls_rtc(&self) -> bool;
    async fn send(&self, frame: &str) -> Result<(), ()>;
    async fn try_send(&self, frame: &str) -> Result<(), ()>;
    async fn poll(&self) -> Option<DataChannelEvent>;
}

pub(super) struct WebRtc(pub(super) Arc<dyn DataChannel>);

#[async_trait::async_trait]
impl Transport for WebRtc {
    async fn close(&self) {
        let _ = self.0.close().await;
    }

    async fn closed(&self) -> bool {
        matches!(
            self.0.ready_state().await,
            Ok(RTCDataChannelState::Closing | RTCDataChannelState::Closed)
        )
    }

    async fn controls_rtc(&self) -> bool {
        self.0
            .label()
            .await
            .is_ok_and(|label| label == CONTROL_LABEL)
    }

    async fn send(&self, frame: &str) -> Result<(), ()> {
        self.0.send_text(frame).await.map_err(|_| ())
    }

    async fn try_send(&self, frame: &str) -> Result<(), ()> {
        self.0.try_send_text(frame).await.map_err(|_| ())
    }

    async fn poll(&self) -> Option<DataChannelEvent> {
        self.0.poll().await
    }
}
