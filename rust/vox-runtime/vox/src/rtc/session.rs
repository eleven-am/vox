//! One RTC or PondSocket PCM session: its peer connection, data channel,
//! conversation and the control events it reports.

mod browser;
mod conversation_link;
mod negotiation;

use std::{sync::Arc, time::Duration};

use serde_json::json;
use tokio::{
    sync::mpsc,
    time::{timeout, Instant},
};

use self::{
    browser::{Browser, BrowserChannelEvent},
    conversation_link::{reserve_conversation, ConversationLink, LinkEvent},
    negotiation::{Connection, ConnectionEvent},
};
use super::{
    media::Playout, peer::Peer, protocol, registry::Attachment, ControlCommand, ControlEvent, Rtc,
    SocketControl, SocketPhase,
};
use crate::{
    access::Owner,
    conversation::{self, Error},
    grpc::wire::{converse_client_message::Msg as Command, converse_server_message::Msg as Event},
};

const IO_TIMEOUT: Duration = Duration::from_secs(2);
const RESCUE_GRACE: Duration = Duration::from_secs(15);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// Runs one attached session until its transport, peer or conversation ends,
/// then reports `rtc.session.closed`.
pub(super) async fn run(
    rtc: Arc<Rtc>,
    id: String,
    attachment: Attachment,
    mut commands: mpsc::Receiver<ControlCommand>,
    output: mpsc::Sender<ControlEvent>,
    socket_control: Option<SocketControl>,
) {
    let Attachment {
        permit: _permit,
        browser_events,
        media,
        owner,
    } = attachment;
    let mut session = Session::new(
        rtc,
        id,
        output,
        browser_events,
        media,
        owner,
        socket_control,
    );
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
    if session.uses_data_channel() {
        let _ = session.publish(ControlEvent::Closed(close_reason)).await;
        session.connection.close().await;
    } else {
        session.connection.close().await;
        let _ = session.publish(ControlEvent::Closed(close_reason)).await;
    }
    session.close_previous().await;
}

/// One attached session. It coordinates the peer connection, the browser's
/// data channel and the conversation, which own their own state.
struct Session {
    rtc: Arc<Rtc>,
    id: String,
    output: mpsc::Sender<ControlEvent>,
    socket_control: Option<SocketControl>,
    browser_events: bool,
    media: bool,
    owner: Owner,
    playout: Arc<Playout>,
    connection: Connection,
    browser: Browser,
    previous: Option<(Peer, Browser)>,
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
        socket_control: Option<SocketControl>,
    ) -> Self {
        Self {
            rtc,
            id,
            output,
            socket_control,
            browser_events,
            media,
            owner,
            playout: Arc::new(Playout::default()),
            connection: Connection::new(),
            browser: Browser::new(),
            previous: None,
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
            let rescue_deadline = self.rescue_deadline();
            let uses_setup_socket = self.socket_phase() == SocketPhase::Setup;
            tokio::select! {
                () = wait_for_setup_socket_loss(&mut self.socket_control), if uses_setup_socket => {
                    return Ok("transport_closed".into());
                },
                _ = self.output.closed() => return Ok("transport_closed".into()),
                () = wait_for_rescue_deadline(rescue_deadline) => return Ok("rescue_timeout".into()),
                _ = tokio::time::sleep_until(self.connection.connect_deadline()),
                    if (self.media && self.connection.awaiting_connection())
                        || (!self.media && input.is_none()) => {
                    return Err(Error::Deadline("RTC connection timed out".into()));
                },
                command = commands.recv(), if pending.is_none() => {
                    let Some(command) = command else { return Ok("transport_closed".into()) };
                    if let Some(reason) = self.handle(command, false, &mut pending).await? {
                        return Ok(reason);
                    }
                },
                event = self.connection.next_event(pending.is_none()) => match event {
                    ConnectionEvent::Peer(event) => {
                        match self.connection.peer_event(event, &mut self.browser, &self.playout).await? {
                            Some(ControlEvent::Disconnected(reason)) => {
                                if !self.begin_rescue() {
                                    self.publish(ControlEvent::Disconnected(reason.clone())).await?;
                                    return Ok(reason);
                                }
                            }
                            Some(event) => {
                                if matches!(&event, ControlEvent::PeerState { event: "rtc.ice_connection_state", state, .. }
                                    if matches!(state.as_str(), "disconnected" | "failed" | "closed"))
                                {
                                    self.begin_rescue();
                                }
                                self.publish(event).await?;
                            }
                            None => (),
                        }
                        self.handoff_to_data_channel().await?;
                    }
                    ConnectionEvent::Microphone(audio) => {
                        if input.is_some() {
                            pending = Some(audio);
                        }
                    }
                    ConnectionEvent::MediaStopped(result) => {
                        if result.is_err() && !self.begin_rescue() { result?; }
                    }
                },
                (prior, Some(message)) = next_browser_message(&mut self.browser, self.previous.as_mut()), if pending.is_none() => match message {
                    BrowserChannelEvent::Open if !prior => {
                        self.browser.opened().await?;
                        self.handoff_to_data_channel().await?;
                    }
                    BrowserChannelEvent::Open => (),
                    BrowserChannelEvent::Message(frame) if frame.control && self.uses_data_channel() => {
                        match protocol::browser_command(&frame.event.event, frame.event.payload, true) {
                            Ok(command) => {
                                if let Some(reason) = self.handle(command, true, &mut pending).await? {
                                    return Ok(reason);
                                }
                            }
                            Err(error) => self.publish(ControlEvent::error(error, true, self.connection.generation())).await?,
                        }
                    }
                    BrowserChannelEvent::Message(frame) if !frame.control => {
                        self.publish(ControlEvent::FromBrowser(frame.event)).await?;
                    }
                    BrowserChannelEvent::Message(_) => (),
                    BrowserChannelEvent::Closed => {
                        if prior {
                            self.close_previous().await;
                        } else {
                            self.browser.detach();
                        }
                        if !self.begin_rescue() {
                            self.publish(ControlEvent::Disconnected("data_channel_closed".into())).await?;
                            return Ok("data_channel_closed".into());
                        }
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

    async fn handle(
        &mut self,
        command: ControlCommand,
        in_band: bool,
        pending: &mut Option<Command>,
    ) -> Result<Option<String>, Error> {
        if !in_band && self.uses_data_channel() {
            return Ok(None);
        }
        match command {
            ControlCommand::Close(reason) => {
                return Ok(Some(if reason.is_empty() {
                    "client_close".into()
                } else {
                    reason
                }));
            }
            ControlCommand::Conversation(Command::SessionUpdate(update)) => {
                if self.conversation.input().is_none() {
                    self.conversation
                        .open(&self.rtc, update, self.media, &self.playout);
                } else {
                    *pending = Some(Command::SessionUpdate(
                        self.conversation.update(update, self.media),
                    ));
                }
            }
            ControlCommand::Conversation(command) if self.conversation.input().is_some() => {
                *pending = Some(command);
            }
            ControlCommand::Conversation(command) => {
                let generation = conversation::command_generation(&command);
                let error = conversation::command_error(
                    "command_invalid",
                    "Send session.update first",
                    generation,
                );
                self.publish_conversation(error).await?;
            }
            command => {
                let generation = command.generation().or(self.connection.generation());
                if let Err(error) = self.command(command, in_band).await {
                    self.publish(ControlEvent::error(error, true, generation))
                        .await?;
                }
            }
        }
        Ok(None)
    }

    async fn command(&mut self, command: ControlCommand, in_band: bool) -> Result<(), Error> {
        match command {
            ControlCommand::Offer(offer) => {
                let answer = if in_band && !offer.restart {
                    self.connection.reoffer(&self.rtc, offer).await?
                } else {
                    if in_band && self.previous.is_some() {
                        return Err(Error::Conflict("RTC restart already in progress".into()));
                    }
                    let (answer, previous) = self
                        .connection
                        .offer(&self.rtc, offer, &self.playout, &self.owner)
                        .await?;
                    match (in_band, previous) {
                        (true, Some(peer)) => {
                            self.previous =
                                Some((peer, std::mem::replace(&mut self.browser, Browser::new())));
                        }
                        (_, previous) => {
                            self.browser.detach();
                            self.close_previous().await;
                            if let Some(peer) = previous {
                                let _ = timeout(IO_TIMEOUT, peer.close()).await;
                            }
                        }
                    }
                    answer
                };
                self.publish(answer).await
            }
            ControlCommand::Candidate {
                candidate,
                generation,
            } => self.connection.candidate(candidate, generation).await,
            ControlCommand::ToBrowser(event) if event.valid() => {
                let browser = self
                    .previous
                    .as_mut()
                    .map_or(&mut self.browser, |(_, browser)| browser);
                browser.queue(&event)?;
                browser.flush().await
            }
            ControlCommand::ToBrowser(_) => {
                Err(Error::Invalid("Invalid browser event name".into()))
            }
            ControlCommand::Conversation(_) | ControlCommand::Close(_) => {
                Err(Error::Internal("RTC command was not routed".into()))
            }
        }
    }

    fn socket_phase(&self) -> SocketPhase {
        self.socket_control
            .as_ref()
            .map_or(SocketPhase::Setup, |control| *control.phase.borrow())
    }

    fn uses_data_channel(&self) -> bool {
        self.socket_phase() == SocketPhase::DataChannel
    }

    fn rescue_deadline(&self) -> Option<Instant> {
        match self.socket_phase() {
            SocketPhase::Rescue { deadline } => Some(deadline),
            _ => None,
        }
    }

    fn begin_rescue(&self) -> bool {
        let Some(control) = &self.socket_control else {
            return false;
        };
        match self.socket_phase() {
            SocketPhase::DataChannel => {
                control.phase.send_replace(SocketPhase::Rescue {
                    deadline: Instant::now() + RESCUE_GRACE,
                });
                true
            }
            SocketPhase::Rescue { .. } => true,
            SocketPhase::Setup => false,
        }
    }

    async fn handoff_to_data_channel(&mut self) -> Result<(), Error> {
        let Some(control) = &self.socket_control else {
            return Ok(());
        };
        if (self.uses_data_channel() && self.previous.is_none())
            || !self.connection.is_connected()
            || !self.browser.controls_rtc()
        {
            return Ok(());
        }
        let (event, payload) = protocol::outgoing(ControlEvent::SocketReady, &self.id);
        let prior_phase = control.phase.send_replace(SocketPhase::DataChannel);
        if let Err(error) = self.browser.control(event, payload).await {
            control.phase.send_replace(prior_phase);
            return Err(error);
        }
        if self.previous.is_some() {
            self.close_previous().await;
            Ok(())
        } else {
            send(&self.output, ControlEvent::SocketReady).await
        }
    }

    async fn close_previous(&mut self) {
        if let Some((peer, _browser)) = self.previous.take() {
            let _ = timeout(IO_TIMEOUT, peer.close()).await;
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
        if self.browser_events && !self.uses_data_channel() {
            if let Some(event) = protocol::native_event(&event, &self.id) {
                self.browser.mirror(&json!(event).to_string()).await;
            }
        }
        self.publish(ControlEvent::Conversation(event)).await
    }

    async fn publish(&self, event: ControlEvent) -> Result<(), Error> {
        if self.uses_data_channel() {
            let (event, payload) = protocol::outgoing(event, &self.id);
            let browser = self
                .previous
                .as_ref()
                .map_or(&self.browser, |(_, browser)| browser);
            if browser.control(event, payload).await.is_err() {
                self.begin_rescue();
            }
            Ok(())
        } else {
            send(&self.output, event).await
        }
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

async fn next_browser_message(
    browser: &mut Browser,
    previous: Option<&mut (Peer, Browser)>,
) -> (bool, Option<BrowserChannelEvent>) {
    match previous {
        Some((_, previous)) => tokio::select! {
            event = browser.next_event() => (false, event),
            event = previous.next_event() => (true, event),
        },
        None => (false, browser.next_event().await),
    }
}

async fn wait_for_setup_socket_loss(socket: &mut Option<SocketControl>) {
    match socket {
        Some(control) => {
            let _ = control.attached.wait_for(|attached| !*attached).await;
        }
        None => std::future::pending().await,
    }
}

async fn wait_for_rescue_deadline(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => std::future::pending().await,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn a_rescue_deadline_fires_after_fifteen_seconds() {
        let started = Instant::now();
        wait_for_rescue_deadline(Some(started + RESCUE_GRACE)).await;
        assert_eq!(started.elapsed(), Duration::from_secs(15));
    }
}
