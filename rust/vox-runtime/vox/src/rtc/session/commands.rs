//! Routes socket and data-channel commands and reports errors to the sender.

use crate::{
    conversation::{self, Error},
    grpc::wire::{self, converse_client_message::Msg as Command},
    rtc::{ControlCommand, ControlEvent},
};

use super::{
    route::{RestartStage, SocketPhase},
    Session,
};

impl Session {
    pub(super) async fn socket_command(
        &mut self,
        command: ControlCommand,
    ) -> Result<Option<String>, Error> {
        let generation = command.generation().or(self.connection.generation());
        let result = match command {
            ControlCommand::Close(_) => self.apply(command).await,
            _ if self.phase().uses_data_channel() => Err(Error::Conflict(
                "RTC control moved to the data channel".into(),
            )),
            ControlCommand::Offer(offer) => self.socket_offer(offer).await.map(|()| None),
            command => self.apply(command).await,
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
        command: ControlCommand,
    ) -> Result<Option<String>, Error> {
        let generation = command.generation().or(self.connection.generation());
        let result = match command {
            ControlCommand::Offer(offer) => self.data_offer(offer).await.map(|()| None),
            command => self.apply(command).await,
        };
        match result {
            Ok(close) => Ok(close),
            Err(error) => {
                self.report_data_error(error, generation).await;
                Ok(None)
            }
        }
    }

    pub(super) async fn report_data_error(&self, error: Error, generation: Option<u64>) {
        if self
            .publish_data(ControlEvent::error(error, true, generation))
            .await
            .is_err()
        {
            self.begin_rescue();
        }
    }

    async fn socket_offer(&mut self, offer: wire::RtcControlOffer) -> Result<(), Error> {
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
        let answer = self.connection.offer(&self.rtc, offer, &self.owner).await?;
        if let Some(route) = &self.route {
            route.offered();
        }
        self.publish_socket(answer).await
    }

    async fn data_offer(&mut self, offer: wire::RtcControlOffer) -> Result<(), Error> {
        if matches!(self.phase(), SocketPhase::Restart { .. }) {
            return Err(Error::Conflict(
                "RTC rescue is already negotiating on the socket".into(),
            ));
        }
        let answer = if offer.restart {
            self.replace_peer(offer).await?
        } else {
            self.connection.offer(&self.rtc, offer, &self.owner).await?
        };
        self.publish_data(answer).await
    }

    async fn apply(&mut self, command: ControlCommand) -> Result<Option<String>, Error> {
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
                    .open(&self.rtc, update, self.media, &self.playout);
            }
            ControlCommand::Conversation(_) if self.pending.is_some() => {
                return Err(Error::Busy("RTC conversation queue stalled".into()))
            }
            ControlCommand::Conversation(Command::SessionUpdate(update)) => {
                self.pending = Some(Command::SessionUpdate(
                    self.conversation.update(update, self.media),
                ));
            }
            ControlCommand::Conversation(command) if self.conversation.input().is_some() => {
                self.pending = Some(command)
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
                self.browser.queue(&event)?;
                self.browser.flush().await?;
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
}
