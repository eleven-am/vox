//! Routes socket and data-channel commands and reports errors to the sender.

use crate::{
    conversation::{self, Error},
    grpc::wire::{self, converse_client_message::Msg as Command},
    rtc::{ControlCommand, ControlEvent, Rtc},
};

use super::{
    route::{RestartStage, SocketPhase},
    Session,
};

impl Session {
    pub(super) async fn socket_command(
        &mut self,
        rtc: &Rtc,
        command: ControlCommand,
    ) -> Result<Option<String>, Error> {
        let generation = command.generation().or(self.connection.generation());
        let result = match command {
            ControlCommand::Close(_) => self.apply(rtc, command).await,
            _ if self.phase().uses_data_channel() => Err(Error::Conflict(
                "RTC control moved to the data channel".into(),
            )),
            ControlCommand::Offer(offer) => self.socket_offer(rtc, offer).await.map(|()| None),
            command => self.apply(rtc, command).await,
        };
        match result {
            Ok(close) => Ok(close),
            Err(error) => {
                self.publish_socket(ControlEvent::error(error, true, generation))
                    .await?;
                Ok(None)
            }
        }
    }

    pub(super) async fn data_command(
        &mut self,
        rtc: &Rtc,
        command: ControlCommand,
    ) -> Result<Option<String>, Error> {
        let generation = command.generation().or(self.connection.generation());
        let result = match command {
            ControlCommand::Offer(offer) => self.data_offer(rtc, offer).await.map(|()| None),
            command => self.apply(rtc, command).await,
        };
        match result {
            Ok(close) => Ok(close),
            Err(error) => {
                self.report_data_error(error, generation).await;
                Ok(None)
            }
        }
    }

    pub(super) async fn report_data_error(&mut self, error: Error, generation: Option<u64>) {
        self.publish_data_or_recover(ControlEvent::error(error, true, generation))
            .await;
    }

    async fn socket_offer(&mut self, rtc: &Rtc, offer: wire::RtcControlOffer) -> Result<(), Error> {
        if matches!(
            self.phase(),
            SocketPhase::Restart {
                stage: RestartStage::AwaitingOffer,
                ..
            }
        ) && !offer.restart
        {
            return Err(Error::Conflict(
                "RTC rescue requires an ICE restart offer".into(),
            ));
        }
        let answer = self.connection.offer(rtc, offer, &self.owner).await?;
        self.record_socket_offer();
        self.publish_socket(answer).await
    }

    async fn data_offer(&mut self, rtc: &Rtc, offer: wire::RtcControlOffer) -> Result<(), Error> {
        if matches!(self.phase(), SocketPhase::Restart { .. }) {
            return Err(Error::Conflict(
                "RTC rescue is already negotiating on the socket".into(),
            ));
        }
        let answer = if offer.restart {
            self.replace_peer(rtc, offer).await?
        } else {
            self.connection.offer(rtc, offer, &self.owner).await?
        };
        self.publish_data(answer).await
    }

    async fn apply(&mut self, rtc: &Rtc, command: ControlCommand) -> Result<Option<String>, Error> {
        match command {
            ControlCommand::Close(reason) => {
                return Ok(Some(if reason.is_empty() {
                    "client_close".into()
                } else {
                    reason
                }))
            }
            ControlCommand::Conversation(Command::SessionUpdate(update))
                if self.conversation.input().is_none() =>
            {
                self.conversation
                    .open(rtc, update, self.media, &self.playout);
            }
            ControlCommand::Conversation(command) if self.conversation.input().is_some() => {
                if let Err(error) = self.enqueue(command) {
                    self.report_queue_error(error).await?;
                }
            }
            ControlCommand::Conversation(command) => {
                let error = conversation::command_error(
                    "command_invalid",
                    "Send session.update first",
                    conversation::command_generation(&command),
                );
                self.publish_conversation(error).await?;
            }
            ControlCommand::Candidate {
                candidate,
                generation,
            } => self.connection.candidate(candidate, generation).await?,
            ControlCommand::ToBrowser(event) if event.valid() => {
                let browser = self.control_browser();
                browser.queue(&event)?;
                browser.flush().await?;
            }
            ControlCommand::ToBrowser(_) => {
                return Err(Error::Invalid("Invalid browser event name".into()))
            }
            ControlCommand::Offer(_) => {
                return Err(Error::Internal("RTC offer was not routed".into()))
            }
        }
        Ok(None)
    }

    /// Enqueues conversation input independently of signaling and hang-up.
    pub(super) fn enqueue(&mut self, command: Command) -> Result<(), Error> {
        let input = self
            .conversation
            .input()
            .ok_or_else(|| Error::Closed("RTC conversation closed".into()))?;
        let command = match command {
            Command::SessionUpdate(update) => {
                Command::SessionUpdate(self.conversation.update(update, self.media))
            }
            command => command,
        };
        self.backlog.submit(&input, command)
    }

    /// Conversation errors follow the live control path without failing negotiation.
    pub(super) async fn report_queue_error(&mut self, error: Error) -> Result<(), Error> {
        let event = ControlEvent::Conversation(conversation::command_error(
            "command_failed",
            error.message(),
            "",
        ));
        self.publish(event).await
    }
}
