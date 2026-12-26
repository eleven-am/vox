//! Multiplexes the session's transports and conversation events.

use std::{future::pending, time::Duration};

use tokio::sync::mpsc;

use super::{
    browser::{BrowserChannelEvent, BrowserMessage},
    conversation_link::{reserve_conversation, LinkEvent},
    negotiation::{ConnectionEvent, PeerUpdate},
    replacement::{next_previous, PreviousEvent},
    route::{wait_for_deadline, RouteEnd, SocketControl},
    Session,
};
use crate::{
    conversation::Error,
    rtc::{protocol, ControlCommand, ControlEvent},
};

const BROWSER_OUTPUT_POLL: Duration = Duration::from_millis(20);

impl Session {
    pub(super) async fn drive(
        &mut self,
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
            let exit = tokio::select! {
                reason = wait_for_route_end(route) => self.route_end(reason).await?,
                _ = self.output.closed() => Some("transport_closed".into()),
                () = wait_for_deadline(deadline) => return Err(Error::Deadline("RTC connection timed out".into())),
                command = commands.recv(), if self.pending.is_none() || self.route.is_some() => {
                    match command {
                        Some(command) => self.socket_command(command).await?,
                        None => Some("transport_closed".into()),
                    }
                },
                event = self.connection.next_event(self.pending.is_none()) => self.connection_event(event).await?,
                Some(event) = self.browser.next_event() => self.browser_event(event).await?,
                event = next_previous(self.previous.as_mut(), self.pending.is_none()) => self.previous_event(event).await?,
                _ = browser_writable.tick(), if self.browser.has_backlog() => {
                    self.browser.flush().await?;
                    None
                },
                event = self.conversation.next_event() => self.link_event(event).await?,
                permit = reserve_conversation(input.as_ref()), if self.pending.is_some() => {
                    permit?.send(self.pending.take());
                    None
                },
            };
            if let Some(reason) = exit {
                return Ok(reason);
            }
        }
    }

    async fn route_end(&mut self, reason: RouteEnd) -> Result<Option<String>, Error> {
        if reason == RouteEnd::RestartTimeout && self.previous.is_some() {
            self.rollback_replacement("RTC replacement did not connect")
                .await?;
            return Ok(None);
        }
        Ok(Some(reason.reason().into()))
    }

    fn connect_deadline(&self, has_input: bool) -> Option<tokio::time::Instant> {
        ((self.media && self.connection.awaiting_connection()) || (!self.media && !has_input))
            .then(|| self.connection.connect_deadline())
    }

    async fn connection_event(&mut self, event: ConnectionEvent) -> Result<Option<String>, Error> {
        match event {
            ConnectionEvent::Peer(event) => {
                let update = self
                    .connection
                    .peer_event(event, &mut self.browser, &self.playout)
                    .await;
                match update {
                    PeerUpdate::None => (),
                    PeerUpdate::Report(event) => self.publish(event).await?,
                    PeerUpdate::PathLost { report, failure } => {
                        let recovering = self.begin_rescue();
                        self.publish(report).await?;
                        if let Some(reason) = failure.filter(|_| !recovering) {
                            return Ok(Some(reason.into()));
                        }
                    }
                    PeerUpdate::Ended(reason) if self.previous.is_some() => {
                        self.rollback_replacement(reason).await?;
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
                self.pending = Some(audio)
            }
            ConnectionEvent::Microphone(_) => (),
            ConnectionEvent::MediaStopped(result) => result?,
        }
        Ok(None)
    }

    async fn previous_event(&mut self, event: PreviousEvent) -> Result<Option<String>, Error> {
        match event {
            PreviousEvent::Browser(BrowserChannelEvent::Message(BrowserMessage::Control(
                frame,
            ))) => match protocol::browser_command(&frame.event, frame.payload, true) {
                Ok(command) => return self.data_command(command).await,
                Err(error) => {
                    self.report_data_error(error, self.connection.generation())
                        .await
                }
            },
            PreviousEvent::Browser(BrowserChannelEvent::Message(BrowserMessage::Application(
                event,
            ))) => {
                self.publish(ControlEvent::FromBrowser(event)).await?;
            }
            PreviousEvent::Browser(BrowserChannelEvent::Invalid) => {
                self.report_data_error(
                    Error::Invalid("Invalid RTC data channel message".into()),
                    self.connection.generation(),
                )
                .await;
            }
            PreviousEvent::Connection(event) => match *event {
                ConnectionEvent::Peer(event) => {
                    if let Some(previous) = &mut self.previous {
                        previous
                            .connection
                            .peer_event(event, &mut previous.browser, &self.playout)
                            .await;
                    }
                }
                ConnectionEvent::Microphone(audio) if self.conversation.input().is_some() => {
                    self.pending = Some(audio);
                }
                _ => (),
            },
            _ => (),
        }
        Ok(None)
    }

    async fn browser_event(&mut self, event: BrowserChannelEvent) -> Result<Option<String>, Error> {
        match event {
            BrowserChannelEvent::Open => {
                self.browser.opened().await?;
                self.handoff().await?;
            }
            BrowserChannelEvent::Message(BrowserMessage::Control(frame)) => {
                match protocol::browser_command(&frame.event, frame.payload, true) {
                    Ok(command) if self.browser.controls_rtc() => {
                        return self.data_command(command).await
                    }
                    Ok(_) => {
                        self.report_data_error(
                            Error::Invalid("RTC commands require the control channel".into()),
                            self.connection.generation(),
                        )
                        .await
                    }
                    Err(error) => {
                        self.report_data_error(error, self.connection.generation())
                            .await
                    }
                }
            }
            BrowserChannelEvent::Message(BrowserMessage::Application(event)) => {
                self.publish(ControlEvent::FromBrowser(event)).await?
            }
            BrowserChannelEvent::Invalid if self.browser.controls_rtc() => {
                self.report_data_error(
                    Error::Invalid("Invalid RTC data channel message".into()),
                    self.connection.generation(),
                )
                .await;
            }
            BrowserChannelEvent::Invalid => (),
            BrowserChannelEvent::Closed => {
                self.browser.detach();
                if !self.begin_rescue() {
                    self.publish(ControlEvent::Disconnected("data_channel_closed".into()))
                        .await?;
                    return Ok(Some("data_channel_closed".into()));
                }
            }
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
