//! The browser's data channel: queued application events to the browser,
//! and validated events from it.

use std::{collections::VecDeque, sync::Arc};

use rtc::data_channel::RTCDataChannelState;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::{sync::mpsc, task::JoinHandle};
use webrtc::data_channel::{DataChannel, DataChannelEvent};

use super::send;
use crate::{
    conversation::Error,
    rtc::{protocol::ApplicationEvent, CONTROL_LABEL},
};

const BROWSER_MESSAGE_BYTES: usize = 64 * 1024;
const MAX_QUEUED_BROWSER_EVENTS: usize = 128;
const MAX_QUEUED_BROWSER_BYTES: usize = 256 * 1024;

/// What the browser's data channel reported.
pub(super) enum BrowserChannelEvent {
    /// The channel opened and can send queued events.
    Open,
    /// A valid application event from the browser.
    Message(BrowserMessage),
    /// An invalid WebSocket-style command envelope arrived on the data channel.
    Invalid,
    /// The channel closed or failed.
    Closed,
}

/// A browser application event or an in-band RTC control command.
pub(super) enum BrowserMessage {
    Control(ApplicationEvent),
    Application(ApplicationEvent),
}

#[derive(Deserialize)]
struct Envelope {
    #[serde(flatten)]
    event: ApplicationEvent,
    #[serde(default)]
    control: bool,
}

enum Channel {
    #[cfg(test)]
    TestControl(mpsc::Sender<String>),
    Detached,
    Opening(Arc<dyn DataChannel>),
    Application(Arc<dyn DataChannel>),
    Control(Arc<dyn DataChannel>),
}

impl Channel {
    fn channel(&self) -> Option<&Arc<dyn DataChannel>> {
        match self {
            Self::Opening(channel) | Self::Application(channel) | Self::Control(channel) => {
                Some(channel)
            }
            #[cfg(test)]
            Self::TestControl(_) => None,
            Self::Detached => None,
        }
    }

    fn open(&self) -> Option<&Arc<dyn DataChannel>> {
        match self {
            Self::Application(channel) | Self::Control(channel) => Some(channel),
            _ => None,
        }
    }
}

/// The current peer's data channel to the browser and the application
/// events queued for it, which outlive a renegotiated peer.
pub(super) struct Browser {
    channel: Channel,
    pending: VecDeque<String>,
    pending_bytes: usize,
    events: mpsc::Receiver<BrowserChannelEvent>,
    event_sender: mpsc::Sender<BrowserChannelEvent>,
    relay: Option<JoinHandle<()>>,
}

impl Browser {
    /// A browser link with no data channel and no queued events.
    pub(super) fn new() -> Self {
        let (event_sender, events) = mpsc::channel(16);
        Self {
            channel: Channel::Detached,
            pending: VecDeque::new(),
            pending_bytes: 0,
            events,
            event_sender,
            relay: None,
        }
    }

    /// Forgets the previous peer's data channel and its reports, keeping
    /// queued events for the next one.
    pub(super) fn detach(&mut self) {
        if let Some(relay) = self.relay.take() {
            relay.abort();
        }
        self.channel = Channel::Detached;
        let (event_sender, events) = mpsc::channel(16);
        self.event_sender = event_sender;
        self.events = events;
    }

    /// Adopts the peer's first data channel. Later channels are ignored.
    pub(super) async fn attach(&mut self, channel: Arc<dyn DataChannel>) {
        if let Some(current) = self.channel.channel() {
            if !matches!(
                current.ready_state().await,
                Ok(RTCDataChannelState::Closing | RTCDataChannelState::Closed)
            ) {
                return;
            }
            self.detach();
        }
        self.channel = Channel::Opening(channel.clone());
        let output = self.event_sender.clone();
        self.relay = Some(tokio::spawn(async move {
            if receive_browser(channel, output.clone()).await.is_err() {
                let _ = output.send(BrowserChannelEvent::Closed).await;
            }
        }));
    }

    /// The next report of the current data channel.
    pub(super) async fn next_event(&mut self) -> Option<BrowserChannelEvent> {
        self.events.recv().await
    }

    /// Marks the data channel open and sends the oldest queued event.
    pub(super) async fn opened(&mut self) -> Result<(), Error> {
        let Channel::Opening(channel) = &self.channel else {
            return Ok(());
        };
        self.channel = if channel
            .label()
            .await
            .is_ok_and(|label| label == CONTROL_LABEL)
        {
            Channel::Control(channel.clone())
        } else {
            Channel::Application(channel.clone())
        };
        self.flush().await
    }

    #[cfg(test)]
    pub(super) fn test_control(&mut self) -> mpsc::Receiver<String> {
        let (sender, receiver) = mpsc::channel(4);
        self.channel = Channel::TestControl(sender);
        receiver
    }

    /// Whether the open browser channel negotiated in-band control.
    pub(super) fn controls_rtc(&self) -> bool {
        #[cfg(test)]
        if matches!(self.channel, Channel::TestControl(_)) {
            return true;
        }
        matches!(self.channel, Channel::Control(_))
    }

    /// Sends a control event on the negotiated data channel.
    pub(super) async fn control(&self, event: &str, payload: Value) -> Result<(), Error> {
        #[cfg(test)]
        if let Channel::TestControl(sender) = &self.channel {
            return send(sender, event.to_owned()).await;
        }
        let Channel::Control(channel) = &self.channel else {
            return Err(Error::Closed("RTC control data channel is closed".into()));
        };
        let frame = json!({"control": true, "event": event, "payload": payload}).to_string();
        tokio::time::timeout(super::IO_TIMEOUT, channel.send_text(&frame))
            .await
            .map_err(|_| Error::Busy("RTC control data channel stalled".into()))?
            .map_err(|_| Error::Closed("RTC control data channel is closed".into()))
    }

    /// Whether queued events wait for the open data channel to accept them.
    pub(super) fn has_backlog(&self) -> bool {
        self.channel.open().is_some() && !self.pending.is_empty()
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
        let Some(channel) = self.channel.open() else {
            return Ok(());
        };
        let Some(payload) = self.pending.front() else {
            return Ok(());
        };
        if channel.try_send_text(payload).await.is_ok() {
            self.pending_bytes -= payload.len();
            self.pending.pop_front();
        }
        Ok(())
    }

    /// Sends `text` on the data channel if there is one, without queueing it
    /// or reporting whether it was accepted.
    pub(super) async fn mirror(&self, text: &str) {
        if let Some(channel) = self.channel.open() {
            let _ = channel.try_send_text(text).await;
        }
    }
}

impl Drop for Browser {
    fn drop(&mut self) {
        if let Some(relay) = self.relay.take() {
            relay.abort();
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
            DataChannelEvent::OnMessage(message) => {
                send(&output, decode(&message.data)).await?;
            }
            DataChannelEvent::OnClose | DataChannelEvent::OnError => break,
            _ => (),
        }
    }
    send(&output, BrowserChannelEvent::Closed).await
}

fn decode(bytes: &[u8]) -> BrowserChannelEvent {
    if bytes.len() <= BROWSER_MESSAGE_BYTES {
        if let Ok(Envelope { mut event, control }) = serde_json::from_slice(bytes) {
            if event.valid() {
                event.event = event.event.trim().into();
                return BrowserChannelEvent::Message(if control {
                    BrowserMessage::Control(event)
                } else {
                    BrowserMessage::Application(event)
                });
            }
        }
    }
    BrowserChannelEvent::Invalid
}
