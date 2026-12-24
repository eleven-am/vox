//! Delivery of conversation events to the client, the `error` event shape and
//! the conversation state the client is told about.

use std::time::Duration;

use tokio::{sync::mpsc, time::timeout};
use vox_stt::SAMPLE_RATE;

use super::error::Error;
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
        .map_err(|_| disconnected())
}

/// The time in milliseconds at recognition sample `sample`.
pub(super) fn milliseconds(sample: u64) -> u32 {
    (sample.saturating_mul(1000) / u64::from(SAMPLE_RATE)).min(u64::from(u32::MAX)) as u32
}

fn disconnected() -> Error {
    Error::Closed("conversation client disconnected".into())
}

/// The conversation state reported to the client in `turn.state_changed`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum State {
    Idle,
    Listening,
    Thinking,
    Speaking,
    Interrupted,
}

impl State {
    fn name(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Listening => "listening",
            Self::Thinking => "thinking",
            Self::Speaking => "speaking",
            Self::Interrupted => "interrupted",
        }
    }
}

/// The client's end of a configured conversation: the event stream to it and
/// the state it was last told about.
pub(super) struct Client {
    output: Sink,
    state: State,
}

impl Client {
    /// A client on `output` that starts in the `idle` state.
    pub(super) fn new(output: Sink) -> Self {
        Self {
            output,
            state: State::Idle,
        }
    }

    /// Sends one event to the client.
    pub(super) async fn emit(&self, event: Event) -> Result<(), Error> {
        publish(&self.output, event).await
    }

    /// Sends `event` only if the client has room for it now; returns whether
    /// it was sent, and fails with [`Error::Closed`] when the client is gone.
    pub(super) fn offer(&self, event: Event) -> Result<bool, Error> {
        match self.output.try_send(event) {
            Ok(()) => Ok(true),
            Err(mpsc::error::TrySendError::Full(_)) => Ok(false),
            Err(mpsc::error::TrySendError::Closed(_)) => Err(disconnected()),
        }
    }

    /// Reports a recoverable command failure, or `session_failed`, to the client.
    pub(super) async fn error(
        &self,
        code: &str,
        message: &str,
        generation: &str,
    ) -> Result<(), Error> {
        self.emit(command_error(code, message, generation)).await
    }

    /// Moves to `next` and reports the change, unless the client is already there.
    pub(super) async fn transition(&mut self, next: State) -> Result<(), Error> {
        if self.state == next {
            return Ok(());
        }
        let previous = std::mem::replace(&mut self.state, next);
        self.emit(Event::StateChanged(wire::ConversationStateChanged {
            state: next.name().into(),
            previous_state: previous.name().into(),
        }))
        .await
    }
}
