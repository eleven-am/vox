//! Multiplexes the session's transports and conversation events.

use std::{future::pending, time::Duration};

use tokio::sync::mpsc;

use super::{
    browser::{BrowserChannelEvent, BrowserMessage},
    conversation_link::LinkEvent,
    negotiation::{ConnectionEvent, PeerUpdate, OLD_ICE_PATH_LOST},
    replacement::{next_previous, PreviousEvent},
    route::{wait_for_deadline, RouteEnd, SocketControl},
    Session,
};
use crate::{
    conversation::Error,
    rtc::{protocol, ControlCommand, ControlEvent, Rtc},
};

const BROWSER_OUTPUT_POLL: Duration = Duration::from_millis(20);

enum FramePermission {
    Control,
    Application,
}

impl Session {
    pub(super) async fn drive(
        &mut self,
        rtc: &Rtc,
        commands: &mut mpsc::Receiver<ControlCommand>,
    ) -> Result<String, Error> {
        if self.media {
            self.publish(ControlEvent::Attached).await?;
        }
        let mut browser_writable = tokio::time::interval(BROWSER_OUTPUT_POLL);
        browser_writable.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            let input = self.conversation.input();
            let deadline = self.connect_deadline(input.is_some());
            let route = self.route.clone();
            let accept_audio = self.backlog.is_empty();
            let flush_browser = self.control_browser().has_backlog();
            let exit = tokio::select! {
                reason = wait_for_route_end(route) => self.route_end(reason).await,
                _ = self.output.closed() => Some("transport_closed".into()),
                () = wait_for_deadline(deadline) => {
                    if self.connect_deadline(input.is_some()).is_none() {
                        continue;
                    }
                    return Err(Error::Deadline("RTC connection timed out".into()));
                }
                command = commands.recv() => {
                    match command {
                        Some(command) => self.socket_command(rtc, command).await?,
                        None => Some("transport_closed".into()),
                    }
                },
                event = self.connection.next_event(accept_audio) => self.connection_event(event).await?,
                Some(event) = self.browser.next_event() => self.browser_event(rtc, event).await?,
                event = next_previous(self.previous.as_mut(), accept_audio) => self.previous_event(rtc, event).await?,
                _ = browser_writable.tick(), if flush_browser => {
                    self.control_browser().flush().await?;
                    None
                },
                event = self.conversation.next_event() => self.link_event(event).await?,
                result = self.backlog.forward(input.as_ref()) => {
                    if let Err(error) = result {
                        self.report_queue_error(error).await?;
                    }
                    None
                },
            };
            if let Some(reason) = exit {
                return Ok(reason);
            }
        }
    }

    async fn route_end(&mut self, reason: RouteEnd) -> Option<String> {
        if reason == RouteEnd::RestartTimeout && self.previous.is_some() {
            self.rollback_replacement("RTC replacement did not connect")
                .await;
            return None;
        }
        Some(reason.reason().into())
    }

    fn connect_deadline(&self, has_input: bool) -> Option<tokio::time::Instant> {
        if self.phase().is_recovering() {
            return None;
        }
        ((self.media && self.connection.awaiting_connection()) || (!self.media && !has_input))
            .then(|| self.connection.connect_deadline())
    }

    pub(super) async fn connection_event(
        &mut self,
        event: ConnectionEvent,
    ) -> Result<Option<String>, Error> {
        match event {
            ConnectionEvent::Peer(event) => {
                let update = self
                    .connection
                    .peer_event(event, &mut self.browser, &self.playout)
                    .await;
                if let Some(reason) = update.path_loss().filter(|_| self.previous.is_some()) {
                    self.rollback_replacement(reason).await;
                    return Ok(None);
                }
                match update {
                    PeerUpdate::None => (),
                    PeerUpdate::Report(event) => self.publish(event).await?,
                    PeerUpdate::PathLost { report, failure } => {
                        let recovering = self.recover_path();
                        self.publish(report).await?;
                        if let Some(reason) = failure.filter(|_| !recovering) {
                            return Ok(Some(reason.into()));
                        }
                    }
                    PeerUpdate::Ended(reason) => {
                        self.publish(ControlEvent::Disconnected(reason.into()))
                            .await?;
                        return Ok(Some(reason.into()));
                    }
                }
                self.handoff().await?;
            }
            ConnectionEvent::Microphone(audio) if self.conversation.input().is_some() => {
                self.enqueue(audio)?
            }
            ConnectionEvent::Microphone(_) => (),
            ConnectionEvent::IceDisconnectTimedOut => {
                self.current_path_lost("RTC ICE path lost").await;
            }
            ConnectionEvent::MediaStopped(result) => result?,
        }
        Ok(None)
    }

    async fn previous_event(
        &mut self,
        rtc: &Rtc,
        event: PreviousEvent,
    ) -> Result<Option<String>, Error> {
        match event {
            PreviousEvent::Browser(BrowserChannelEvent::Closed) => {
                if let Some(previous) = &mut self.previous {
                    previous.browser.detach();
                }
                self.lose_previous_path("Old RTC control channel closed")
                    .await;
            }
            PreviousEvent::Browser(event) => {
                return self
                    .in_band_frame(rtc, event, FramePermission::Control)
                    .await
            }
            PreviousEvent::Connection(event) => self.previous_connection_event(*event).await?,
        }
        Ok(None)
    }

    pub(super) async fn previous_connection_event(
        &mut self,
        event: ConnectionEvent,
    ) -> Result<(), Error> {
        match event {
            ConnectionEvent::Peer(event) => {
                if let Some(previous) = &mut self.previous {
                    let update = previous
                        .connection
                        .peer_event(event, &mut previous.browser, &self.playout)
                        .await;
                    if let Some(reason) = update.path_loss() {
                        self.rollback_replacement(reason).await;
                    }
                }
            }
            ConnectionEvent::Microphone(audio) if self.conversation.input().is_some() => {
                self.enqueue(audio)?;
            }
            ConnectionEvent::IceDisconnectTimedOut => {
                self.lose_previous_path(OLD_ICE_PATH_LOST).await;
            }
            ConnectionEvent::MediaStopped(Err(_)) => {
                self.lose_previous_path("Old RTC media stopped").await;
            }
            _ => (),
        }
        Ok(())
    }

    async fn browser_event(
        &mut self,
        rtc: &Rtc,
        event: BrowserChannelEvent,
    ) -> Result<Option<String>, Error> {
        match event {
            BrowserChannelEvent::Open => {
                self.browser.opened().await?;
                self.handoff().await?;
            }
            BrowserChannelEvent::Closed => {
                self.browser.detach();
                if !self.current_path_lost("RTC control channel closed").await {
                    self.publish(ControlEvent::Disconnected("data_channel_closed".into()))
                        .await?;
                    return Ok(Some("data_channel_closed".into()));
                }
            }
            frame => {
                let permission = if self.browser.controls_rtc() {
                    FramePermission::Control
                } else {
                    FramePermission::Application
                };
                return self.in_band_frame(rtc, frame, permission).await;
            }
        }
        Ok(None)
    }

    async fn in_band_frame(
        &mut self,
        rtc: &Rtc,
        event: BrowserChannelEvent,
        permission: FramePermission,
    ) -> Result<Option<String>, Error> {
        let error = match event {
            BrowserChannelEvent::Message(BrowserMessage::Control(frame)) => {
                match protocol::browser_command(&frame.event, frame.payload, true) {
                    Ok(command) if matches!(permission, FramePermission::Control) => {
                        return self.data_command(rtc, command).await
                    }
                    Ok(_) => Some(Error::Invalid(
                        "RTC commands require the control channel".into(),
                    )),
                    Err(error) => Some(error),
                }
            }
            BrowserChannelEvent::Message(BrowserMessage::Application(event)) => {
                self.publish(ControlEvent::FromBrowser(event)).await?;
                None
            }
            BrowserChannelEvent::Invalid if matches!(permission, FramePermission::Control) => {
                Some(Error::Invalid("Invalid RTC data channel message".into()))
            }
            _ => None,
        };
        if let Some(error) = error {
            self.report_data_error(error, self.connection.generation())
                .await;
        }
        Ok(None)
    }

    async fn link_event(&mut self, event: LinkEvent) -> Result<Option<String>, Error> {
        match event {
            LinkEvent::Event(event) => self.conversation_event(*event).await?,
            LinkEvent::Ended(result) => {
                result?;
                while let Some(event) = self.conversation.queued_event() {
                    self.conversation_event(event).await?;
                }
                return Ok(Some("conversation_closed".into()));
            }
        }
        Ok(None)
    }
}

async fn wait_for_route_end(route: Option<SocketControl>) -> RouteEnd {
    match route {
        Some(route) => route.wait_for_end().await,
        None => pending().await,
    }
}
