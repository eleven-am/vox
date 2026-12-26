//! Runs one RTC or PondSocket PCM session and relays its conversation events.

mod backlog;
mod browser;
mod commands;
mod conversation_link;
mod drive;
mod negotiation;
mod replacement;
pub(super) mod route;
#[cfg(test)]
mod tests;
mod transport;

use std::{sync::Arc, time::Duration};

use serde_json::json;
use tokio::{
    sync::{mpsc, OwnedSemaphorePermit},
    time::timeout,
};

use self::{
    backlog::Backlog,
    browser::Browser,
    conversation_link::ConversationLink,
    negotiation::Connection,
    replacement::Previous,
    route::{Handoff, SocketControl, SocketPhase},
};
use super::{media::Playout, protocol, registry::Attachment, ControlCommand, ControlEvent, Rtc};
use crate::{
    access::Owner, conversation::Error, grpc::wire::converse_server_message::Msg as Event,
};

const IO_TIMEOUT: Duration = Duration::from_secs(2);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// The session's resources, transport, and control queues.
pub(super) struct Launch {
    pub(super) rtc: Arc<Rtc>,
    pub(super) id: String,
    pub(super) attachment: Attachment,
    pub(super) commands: mpsc::Receiver<ControlCommand>,
    pub(super) output: mpsc::Sender<ControlEvent>,
    pub(super) route: Option<SocketControl>,
}

/// Runs a session and marks it ended before tearing down its transports.
pub(super) async fn run(launch: Launch) {
    let Launch {
        rtc,
        id,
        attachment,
        mut commands,
        output,
        route,
    } = launch;
    let Attachment {
        permit,
        browser_events,
        media,
        owner,
    } = attachment;
    let mut session = Session {
        id,
        output,
        route,
        browser_events,
        media,
        owner,
        playout: Arc::default(),
        connection: Connection::new(),
        browser: Browser::new(),
        previous: None,
        conversation: ConversationLink::new(),
        backlog: Backlog::default(),
    };
    let result = session.drive(&rtc, &mut commands).await;
    let uses_data_channel = session.uses_data_channel();
    session.end_route();
    session.conversation.abort();
    if uses_data_channel {
        session.teardown_data(result).await;
    } else {
        session.teardown_socket(result, permit).await;
    }
}

struct Session {
    id: String,
    output: mpsc::Sender<ControlEvent>,
    route: Option<SocketControl>,
    browser_events: bool,
    media: bool,
    owner: Owner,
    playout: Arc<Playout>,
    connection: Connection,
    browser: Browser,
    previous: Option<Previous>,
    conversation: ConversationLink,
    backlog: Backlog,
}

impl Session {
    fn uses_data_channel(&self) -> bool {
        self.route
            .as_ref()
            .is_some_and(|route| route.phase().uses_data_channel())
    }

    fn recover_path(&self) -> bool {
        self.route
            .as_ref()
            .is_some_and(SocketControl::start_or_continue_recovery)
    }

    fn end_route(&self) {
        if let Some(route) = &self.route {
            route.end();
        }
    }

    fn record_socket_offer(&self) {
        if let Some(route) = &self.route {
            route.offered();
        }
    }

    fn start_replacement(&self) {
        if let Some(route) = &self.route {
            route.in_band_restart();
        }
    }

    async fn handoff(&mut self) -> Result<(), Error> {
        if !self.connection.is_connected() || !self.browser.controls_rtc() {
            return Ok(());
        }
        let handoff = self
            .route
            .as_ref()
            .map_or(Handoff::None, SocketControl::handoff);
        if handoff == Handoff::None {
            return Ok(());
        }
        let (event, payload) = protocol::outgoing(
            ControlEvent::SocketReady(self.connection.generation()),
            &self.id,
        );
        if let Err(error) = self.browser.control(event, payload).await {
            if self.previous.is_some() {
                self.rollback_replacement("Replacement control channel could not send ready")
                    .await;
                return Ok(());
            }
            if self.recover_path() {
                self.browser.retire().await;
                if let Some(route) = &self.route {
                    route.release_failed_handoff().await;
                }
                return Ok(());
            }
            return Err(error);
        }
        if self.previous.is_some() {
            self.stop_previous_media().await;
            self.connection.activate(&self.playout);
        }
        if handoff == Handoff::Socket {
            self.publish_socket(ControlEvent::SocketReady(self.connection.generation()))
                .await?;
        }
        Ok(())
    }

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

    async fn publish_conversation(&mut self, event: Event) -> Result<(), Error> {
        if self.browser_events && !self.uses_data_channel() {
            if let Some(event) = protocol::native_event(&event, &self.id) {
                self.browser.mirror(&json!(event).to_string()).await;
            }
        }
        self.publish(ControlEvent::Conversation(event)).await
    }

    async fn publish(&mut self, event: ControlEvent) -> Result<(), Error> {
        if self.uses_data_channel() {
            self.publish_data_or_recover(event).await;
            Ok(())
        } else {
            self.publish_socket(event).await
        }
    }

    /// The retained path carries control and application events until handoff.
    fn control_browser(&mut self) -> &mut Browser {
        self.previous
            .as_mut()
            .map_or(&mut self.browser, |prior| &mut prior.browser)
    }

    async fn publish_data(&mut self, event: ControlEvent) -> Result<(), Error> {
        let (event, payload) = protocol::outgoing(event, &self.id);
        self.control_browser().control(event, payload).await
    }

    async fn publish_socket(&self, event: ControlEvent) -> Result<(), Error> {
        send(&self.output, event).await
    }

    async fn publish_data_or_recover(&mut self, event: ControlEvent) {
        if self.publish_data(event).await.is_ok() {
            return;
        }
        if self.previous.is_some() {
            self.lose_previous_path("Old RTC control channel could not send")
                .await;
        } else {
            self.recover_path();
        }
    }

    async fn teardown_data(&mut self, result: Result<String, Error>) {
        let TerminalEvents { error, closed } = self.terminal_events(result);
        if let Some(error) = error {
            let _ = self.publish_data(error).await;
        }
        let _ = self.publish_data(closed).await;
        self.close_media().await;
    }

    async fn close_media(&mut self) {
        self.connection.close().await;
        self.close_previous().await;
        self.playout.sender_aborted();
    }

    /// Releases the call slot after media teardown and before advertising closure.
    async fn teardown_socket(
        &mut self,
        result: Result<String, Error>,
        permit: OwnedSemaphorePermit,
    ) {
        let TerminalEvents { error, closed } = self.terminal_events(result);
        if let Some(error) = error {
            let _ = self.publish_socket(error).await;
        }
        self.close_media().await;
        drop(permit);
        let _ = self.publish_socket(closed).await;
    }

    fn terminal_events(&self, result: Result<String, Error>) -> TerminalEvents {
        match result {
            Ok(reason) => TerminalEvents {
                error: None,
                closed: ControlEvent::Closed(reason),
            },
            Err(error) => TerminalEvents {
                error: Some(ControlEvent::error(
                    error,
                    false,
                    self.connection.generation(),
                )),
                closed: ControlEvent::Closed("session_failed".into()),
            },
        }
    }

    fn phase(&self) -> SocketPhase {
        self.route
            .as_ref()
            .map_or(SocketPhase::Setup, SocketControl::phase)
    }
}

struct TerminalEvents {
    error: Option<ControlEvent>,
    closed: ControlEvent,
}

async fn send<T>(output: &mpsc::Sender<T>, event: T) -> Result<(), Error> {
    timeout(IO_TIMEOUT, output.send(event))
        .await
        .map_err(|_| Error::Busy("RTC session queue stalled".into()))?
        .map_err(|_| Error::Closed("RTC session closed".into()))
}
