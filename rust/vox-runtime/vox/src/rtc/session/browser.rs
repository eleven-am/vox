//! The browser's data channel: queued application events to the browser,
//! and validated events from it.

use std::sync::Arc;

use serde_json::json;
use tokio::sync::mpsc;
use webrtc::data_channel::{DataChannel, DataChannelEvent};

use super::{send, Session};
use crate::{conversation::Error, rtc::protocol::ApplicationEvent};

const BROWSER_MESSAGE_BYTES: usize = 64 * 1024;
const MAX_QUEUED_BROWSER_EVENTS: usize = 128;
const MAX_QUEUED_BROWSER_BYTES: usize = 256 * 1024;

impl Session {
    /// Queues an application event for the browser, rejecting one over 64 KiB
    /// and failing with [`Error::Busy`] while the queue is full.
    pub(super) fn queue_browser_event(&mut self, event: &ApplicationEvent) -> Result<(), Error> {
        let payload = json!(event).to_string();
        if payload.len() > BROWSER_MESSAGE_BYTES {
            return Err(Error::Invalid("Browser event is too large".into()));
        }
        if self.pending_browser.len() >= MAX_QUEUED_BROWSER_EVENTS
            || self.pending_browser_bytes + payload.len() > MAX_QUEUED_BROWSER_BYTES
        {
            return Err(Error::Busy("Too many pending browser events".into()));
        }
        self.pending_browser_bytes += payload.len();
        self.pending_browser.push_back(payload);
        Ok(())
    }

    /// Sends the oldest queued event if the data channel is open and accepts it.
    pub(super) async fn flush_browser_event(&mut self) -> Result<(), Error> {
        let Some(channel) = &self.data else {
            return Ok(());
        };
        let Some(payload) = self.pending_browser.front() else {
            return Ok(());
        };
        if self.data_open && channel.try_send_text(payload).await.is_ok() {
            self.pending_browser_bytes -= payload.len();
            self.pending_browser.pop_front();
        }
        Ok(())
    }
}

/// What the browser's data channel reported.
pub(super) enum BrowserChannelEvent {
    /// The channel opened and can send queued events.
    Open,
    /// A valid application event from the browser.
    Message(ApplicationEvent),
    /// The channel closed or failed.
    Closed,
}

/// Forwards valid application events from the browser's data channel until
/// it closes.
pub(super) async fn receive_browser(
    channel: Arc<dyn DataChannel>,
    output: mpsc::Sender<BrowserChannelEvent>,
) -> Result<(), Error> {
    while let Some(event) = channel.poll().await {
        match event {
            DataChannelEvent::OnOpen => send(&output, BrowserChannelEvent::Open).await?,
            DataChannelEvent::OnMessage(message) if message.data.len() <= BROWSER_MESSAGE_BYTES => {
                if let Ok(mut event) = serde_json::from_slice::<ApplicationEvent>(&message.data) {
                    if event.valid() {
                        event.event = event.event.trim().into();
                        send(&output, BrowserChannelEvent::Message(event)).await?;
                    }
                }
            }
            DataChannelEvent::OnClose | DataChannelEvent::OnError => break,
            _ => (),
        }
    }
    send(&output, BrowserChannelEvent::Closed).await
}
