//! The browser's data channel: queued application events to the browser,
//! and validated events from it.

use std::{collections::VecDeque, future::Future, sync::Arc};

use serde_json::json;
use tokio::sync::mpsc;
use webrtc::data_channel::{DataChannel, DataChannelEvent};

use super::send;
use crate::{conversation::Error, rtc::protocol::ApplicationEvent};

const BROWSER_MESSAGE_BYTES: usize = 64 * 1024;
const MAX_QUEUED_BROWSER_EVENTS: usize = 128;
const MAX_QUEUED_BROWSER_BYTES: usize = 256 * 1024;

/// What the browser's data channel reported.
pub(super) enum BrowserChannelEvent {
    /// The channel opened and can send queued events.
    Open,
    /// A valid application event from the browser.
    Message(ApplicationEvent),
    /// The channel closed or failed.
    Closed,
}

/// The current peer's data channel to the browser and the application
/// events queued for it, which outlive a renegotiated peer.
pub(super) struct Browser {
    channel: Option<Arc<dyn DataChannel>>,
    open: bool,
    pending: VecDeque<String>,
    pending_bytes: usize,
    events: mpsc::Receiver<BrowserChannelEvent>,
    event_sender: mpsc::Sender<BrowserChannelEvent>,
}

impl Browser {
    /// A browser link with no data channel and no queued events.
    pub(super) fn new() -> Self {
        let (event_sender, events) = mpsc::channel(16);
        Self {
            channel: None,
            open: false,
            pending: VecDeque::new(),
            pending_bytes: 0,
            events,
            event_sender,
        }
    }

    /// Forgets the previous peer's data channel and its reports, keeping
    /// queued events for the next one.
    pub(super) fn detach(&mut self) {
        self.channel = None;
        self.open = false;
        let (event_sender, events) = mpsc::channel(16);
        self.event_sender = event_sender;
        self.events = events;
    }

    /// Adopts the peer's first data channel and returns the task that
    /// forwards its reports; later channels are ignored.
    pub(super) fn attach(
        &mut self,
        channel: Arc<dyn DataChannel>,
    ) -> Option<impl Future<Output = Result<(), Error>> + Send + 'static> {
        if self.channel.is_some() {
            return None;
        }
        self.channel = Some(channel.clone());
        Some(receive_browser(channel, self.event_sender.clone()))
    }

    /// The next report of the current data channel.
    pub(super) async fn next_event(&mut self) -> Option<BrowserChannelEvent> {
        self.events.recv().await
    }

    /// Marks the data channel open and sends the oldest queued event.
    pub(super) async fn opened(&mut self) -> Result<(), Error> {
        self.open = true;
        self.flush().await
    }

    /// Whether queued events wait for the open data channel to accept them.
    pub(super) fn has_backlog(&self) -> bool {
        self.open && !self.pending.is_empty()
    }

    /// Queues an application event for the browser, rejecting one over 64 KiB
    /// and failing with [`Error::Busy`] while the queue is full.
    pub(super) fn queue(&mut self, event: &ApplicationEvent) -> Result<(), Error> {
        let payload = json!(event).to_string();
        if payload.len() > BROWSER_MESSAGE_BYTES {
            return Err(Error::Invalid("Browser event is too large".into()));
        }
        if self.pending.len() >= MAX_QUEUED_BROWSER_EVENTS
            || self.pending_bytes + payload.len() > MAX_QUEUED_BROWSER_BYTES
        {
            return Err(Error::Busy("Too many pending browser events".into()));
        }
        self.pending_bytes += payload.len();
        self.pending.push_back(payload);
        Ok(())
    }

    /// Sends the oldest queued event if the data channel is open and accepts it.
    pub(super) async fn flush(&mut self) -> Result<(), Error> {
        let Some(channel) = &self.channel else {
            return Ok(());
        };
        let Some(payload) = self.pending.front() else {
            return Ok(());
        };
        if self.open && channel.try_send_text(payload).await.is_ok() {
            self.pending_bytes -= payload.len();
            self.pending.pop_front();
        }
        Ok(())
    }

    /// Sends `text` on the data channel if there is one, without queueing it
    /// or reporting whether it was accepted.
    pub(super) async fn mirror(&self, text: &str) {
        if let Some(channel) = &self.channel {
            let _ = channel.try_send_text(text).await;
        }
    }
}

/// Forwards valid application events from the browser's data channel until
/// it closes.
async fn receive_browser(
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
