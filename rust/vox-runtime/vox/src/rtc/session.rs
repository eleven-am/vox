//! One RTC or PondSocket PCM session: its peer connection, data channel,
//! conversation and the control events it reports.

mod browser;
mod conversation_link;
mod negotiation;

use std::{sync::Arc, time::Duration};

use serde_json::json;
use tokio::{sync::mpsc, time::timeout};

use self::{
    browser::{Browser, BrowserChannelEvent},
    conversation_link::{reserve_conversation, ConversationLink, LinkEvent},
    negotiation::{Connection, ConnectionEvent},
};
use super::{media::Playout, protocol, registry::Attachment, ControlCommand, ControlEvent, Rtc};
use crate::{
    access::Owner,
    conversation::{self, Error},
    grpc::wire::{converse_client_message::Msg as Command, converse_server_message::Msg as Event},
};

const IO_TIMEOUT: Duration = Duration::from_secs(2);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// Runs one attached session until the client closes it, its peer or
/// conversation ends, its owner's credential expires, or it fails, then reports `rtc.session.closed`.
pub(super) async fn run(
    rtc: Arc<Rtc>,
    id: String,
    attachment: Attachment,
    mut commands: mpsc::Receiver<ControlCommand>,
    output: mpsc::Sender<ControlEvent>,
) {
    let Attachment {
        permit: _permit,
        browser_events,
        media,
        owner,
    } = attachment;
    let mut session = Session::new(rtc, id, output, browser_events, media, owner);
    let close_reason = match session.drive(&mut commands).await {
        Ok(reason) => reason,
        Err(status) => {
            let generation = session.connection.generation();
            let _ = session
                .publish(ControlEvent::error(status, false, generation))
                .await;
            "session_failed".into()
        }
    };
    session.conversation.abort();
    session.connection.close().await;
    let _ = session.publish(ControlEvent::Closed(close_reason)).await;
}

/// One attached session. It coordinates the peer connection, the browser's
/// data channel and the conversation, which own their own state.
struct Session {
    rtc: Arc<Rtc>,
    id: String,
    output: mpsc::Sender<ControlEvent>,
    browser_events: bool,
    media: bool,
    owner: Owner,
    playout: Arc<Playout>,
    connection: Connection,
    browser: Browser,
    conversation: ConversationLink,
}

impl Session {
    fn new(
        rtc: Arc<Rtc>,
        id: String,
        output: mpsc::Sender<ControlEvent>,
        browser_events: bool,
        media: bool,
        owner: Owner,
    ) -> Self {
        Self {
            rtc,
            id,
            output,
            browser_events,
            media,
            owner,
            playout: Arc::new(Playout::default()),
            connection: Connection::new(),
            browser: Browser::new(),
            conversation: ConversationLink::new(),
        }
    }

    async fn drive(
        &mut self,
        commands: &mut mpsc::Receiver<ControlCommand>,
    ) -> Result<String, Error> {
        if self.media {
            self.publish(ControlEvent::Attached).await?;
        }
        let mut pending = None;
        let mut browser_writable = tokio::time::interval(Duration::from_millis(20));
        browser_writable.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            let input = self.conversation.input();
            tokio::select! {
                _ = self.output.closed() => return Ok("transport_closed".into()),
                () = self.owner.deadline.passed() => return Ok("credential_expired".into()),
                _ = tokio::time::sleep_until(self.connection.connect_deadline()),
                    if (self.media && self.connection.awaiting_connection())
                        || (!self.media && input.is_none()) => {
                    return Err(Error::Deadline("RTC connection timed out".into()));
                },
                command = commands.recv(), if pending.is_none() => match command {
                    Some(ControlCommand::Close(reason)) => return Ok(if reason.is_empty() { "client_close".into() } else { reason }),
                    Some(ControlCommand::Conversation(Command::SessionUpdate(update))) if input.is_none() => {
                        self.conversation.open(&self.rtc, update, self.media, &self.playout);
                    }
                    Some(ControlCommand::Conversation(Command::SessionUpdate(update))) if input.is_some() => {
                        pending = Some(Command::SessionUpdate(self.conversation.update(update, self.media)));
                    }
                    Some(ControlCommand::Conversation(command)) if input.is_some() => pending = Some(command),
                    Some(ControlCommand::Conversation(command)) => {
                        let generation = conversation::command_generation(&command);
                        let error = conversation::command_error("command_invalid", "Send session.update first", generation);
                        self.publish_conversation(error).await?;
                    }
                    Some(command) => {
                        let generation = command.generation().or(self.connection.generation());
                        if let Err(error) = self.command(command).await {
                            self.publish(ControlEvent::error(error, true, generation)).await?;
                        }
                    }
                    None => return Ok("transport_closed".into()),
                },
                event = self.connection.next_event(pending.is_none()) => match event {
                    ConnectionEvent::Peer(event) => {
                        let closed = self.connection.peer_event(event, &mut self.browser, &self.playout, &self.output).await?;
                        if let Some(reason) = closed {
                            self.publish(ControlEvent::Disconnected(reason.into())).await?;
                            return Ok(reason.into());
                        }
                    }
                    ConnectionEvent::Microphone(audio) => {
                        if input.is_some() {
                            pending = Some(audio);
                        }
                    }
                    ConnectionEvent::MediaStopped(result) => result?,
                },
                Some(message) = self.browser.next_event() => match message {
                    BrowserChannelEvent::Open => self.browser.opened().await?,
                    BrowserChannelEvent::Message(event) => self.publish(ControlEvent::FromBrowser(event)).await?,
                    BrowserChannelEvent::Closed => {
                        self.publish(ControlEvent::Disconnected("data_channel_closed".into())).await?;
                        return Ok("data_channel_closed".into());
                    }
                },
                _ = browser_writable.tick(), if self.browser.has_backlog() => self.browser.flush().await?,
                event = self.conversation.next_event() => match event {
                    LinkEvent::Event(event) => self.conversation_event(*event).await?,
                    LinkEvent::Ended(result) => {
                        result?;
                        while let Some(event) = self.conversation.queued_event() {
                            self.conversation_event(event).await?;
                        }
                        return Ok("conversation_closed".into());
                    }
                },
                permit = reserve_conversation(input.as_ref()), if pending.is_some() => {
                    permit?.send(pending.take());
                },
            }
        }
    }

    async fn command(&mut self, command: ControlCommand) -> Result<(), Error> {
        match command {
            ControlCommand::Offer(offer) => {
                self.connection
                    .offer(
                        &self.rtc,
                        offer,
                        &mut self.browser,
                        &self.playout,
                        &self.output,
                        &self.owner,
                    )
                    .await
            }
            ControlCommand::Candidate {
                candidate,
                generation,
            } => self.connection.candidate(candidate, generation).await,
            ControlCommand::ToBrowser(event) if event.valid() => {
                self.browser.queue(&event)?;
                self.browser.flush().await
            }
            ControlCommand::ToBrowser(_) => {
                Err(Error::Invalid("Invalid browser event name".into()))
            }
            ControlCommand::Conversation(_) => Err(Error::Internal(
                "RTC conversation command was not routed".into(),
            )),
            ControlCommand::Close(_) => Err(Error::Internal("RTC close was not routed".into())),
        }
    }

    /// Routes one conversation event: `session.created` as
    /// `session.configured`, reply audio to the playout of a media session,
    /// and every other event to the control channel.
    async fn conversation_event(&mut self, event: Event) -> Result<(), Error> {
        if let Event::SessionCreated(session) = event {
            return self.publish(self.conversation.configured(session)).await;
        }
        if !self.media {
            return self.publish(ControlEvent::Conversation(event)).await;
        }
        match &event {
            Event::AudioSuspend(hold) => self.playout.suspend(&hold.response_id, hold.candidate_id),
            Event::AudioResume(hold) => self.playout.resume(&hold.response_id, hold.candidate_id),
            _ => (),
        }
        match event {
            Event::AudioDelta(audio) => self.playout.enqueue(audio),
            event => self.publish_conversation(event).await,
        }
    }

    /// Publishes a conversation event on the control channel, mirroring the
    /// browser-facing ones onto the data channel when enabled.
    async fn publish_conversation(&self, event: Event) -> Result<(), Error> {
        if self.browser_events {
            if let Some(event) = protocol::native_event(&event, &self.id) {
                self.browser.mirror(&json!(event).to_string()).await;
            }
        }
        self.publish(ControlEvent::Conversation(event)).await
    }

    async fn publish(&self, event: ControlEvent) -> Result<(), Error> {
        send(&self.output, event).await
    }
}

/// Sends `event` on a session queue, failing when it stalls for two seconds
/// or closes.
async fn send<T>(output: &mpsc::Sender<T>, event: T) -> Result<(), Error> {
    timeout(IO_TIMEOUT, output.send(event))
        .await
        .map_err(|_| Error::Busy("RTC session queue stalled".into()))?
        .map_err(|_| Error::Closed("RTC session closed".into()))
}
