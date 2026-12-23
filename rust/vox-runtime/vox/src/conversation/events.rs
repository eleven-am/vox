//! Delivery of conversation events to the client and the `error` event shape.

use std::time::Duration;

use tokio::{sync::mpsc, time::timeout};
use vox_stt::SAMPLE_RATE;

use super::{error::Error, session::Session};
use crate::grpc::wire::{
    self, converse_client_message::Msg as Command, converse_server_message::Msg as Event,
};

const OUTPUT_DEADLINE: Duration = Duration::from_secs(2);

/// The channel that carries conversation events to the client's transport.
pub(super) type Sink = mpsc::Sender<Event>;

/// The response generation a command refers to, or `""` for commands that
/// refer to none.
pub(crate) fn command_generation(command: &Command) -> &str {
    match command {
        Command::ResponseStart(command) => &command.generation_id,
        Command::ResponseDelta(command) => &command.generation_id,
        Command::ResponseCommit(command) => &command.generation_id,
        Command::ResponseCancel(command) => &command.generation_id,
        Command::ResponseReplaceText(_) | Command::SessionUpdate(_) | Command::AudioAppend(_) => "",
    }
}

/// A conversation `error` event; every code except `session_failed` is recoverable.
pub(crate) fn command_error(code: &str, message: &str, generation: &str) -> Event {
    Event::Error(wire::ConversationError {
        code: code.into(),
        message: message.into(),
        recoverable: code != "session_failed",
        generation_id: generation.into(),
    })
}

/// Sends `event` to the client, failing with [`Error::Busy`] when the client
/// stops reading for two seconds and [`Error::Closed`] when it disconnects.
pub(super) async fn publish(output: &Sink, event: Event) -> Result<(), Error> {
    timeout(OUTPUT_DEADLINE, output.send(event))
        .await
        .map_err(|_| Error::Busy("conversation output stalled".into()))?
        .map_err(|_| Error::Closed("conversation client disconnected".into()))
}

/// The time in milliseconds at recognition sample `sample`.
pub(super) fn milliseconds(sample: u64) -> u32 {
    (sample.saturating_mul(1000) / u64::from(SAMPLE_RATE)).min(u64::from(u32::MAX)) as u32
}

impl Session {
    /// Reports a recoverable command failure, or `session_failed`, to the client.
    pub(super) async fn error(
        &self,
        code: &str,
        message: &str,
        generation: &str,
    ) -> Result<(), Error> {
        self.emit(command_error(code, message, generation)).await
    }

    /// Sends one event to the client.
    pub(super) async fn emit(&self, event: Event) -> Result<(), Error> {
        publish(&self.output, event).await
    }
}
