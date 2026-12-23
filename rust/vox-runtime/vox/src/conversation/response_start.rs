//! `response.start`: validating a new reply generation and opening its synthesis.

use super::{
    error::Error,
    response::Response,
    session::{Session, State},
};
use crate::{
    grpc::wire::{self, converse_server_message::Msg as Event},
    models::Kind,
};

const MAX_GENERATIONS: usize = 4096;
const MAX_GENERATION_ID_BYTES: usize = 128;

impl Session {
    /// Starts a reply, or answers why it cannot start with a recoverable error.
    ///
    /// A start that supersedes the active generation replaces it once the new
    /// synthesis opens; repeating the active uncommitted generation is a no-op.
    pub(super) async fn start(
        &mut self,
        command: wire::ConversationResponseStart,
    ) -> Result<(), Error> {
        let generation = &command.generation_id;
        if generation.len() > MAX_GENERATION_ID_BYTES
            || (!generation.is_empty() && self.generations.len() >= MAX_GENERATIONS)
        {
            return self
                .error(
                    "command_invalid",
                    "generation identity limit exceeded",
                    generation,
                )
                .await;
        }
        if self.reject_response_before_final(generation).await? {
            return Ok(());
        }
        let supersedes = &command.supersedes_generation_id;
        if !supersedes.is_empty() {
            if generation.is_empty() || generation == supersedes {
                return self
                    .error(
                        "command_invalid",
                        "replacement requires distinct generation IDs",
                        generation,
                    )
                    .await;
            }
            if !self
                .response
                .as_ref()
                .is_some_and(|active| active.id.generation == *supersedes)
            {
                return self
                    .error(
                        "response_stale_generation",
                        "stale response generation",
                        generation,
                    )
                    .await;
            }
        } else if let Some(active) = &self.response {
            if !active.is_committed() && active.id.generation == *generation {
                return Ok(());
            }
            return self
                .error(
                    "response_already_active",
                    "response already active",
                    generation,
                )
                .await;
        }
        if !generation.is_empty() && self.generations.contains(generation) {
            return self
                .error(
                    "response_stale_generation",
                    "response generation has already been used",
                    generation,
                )
                .await;
        }
        let mut output = command.output.unwrap_or_default();
        if let Some(model) = &mut output.model {
            match self.vox.select_requested_model(model, Kind::Tts) {
                Ok(selected) if selected != model.as_str() => *model = selected.into(),
                Ok(_) => (),
                Err(error) => {
                    return self
                        .error("command_invalid", error.message(), generation)
                        .await
                }
            }
        }
        let reply = self.vox.tts.open_reply(&self.voice, output).await;
        let response = match reply.and_then(|reply| {
            Response::start(
                reply,
                self.settings.sample_rate,
                generation.clone(),
                self.settings.allow_interruptions && command.allow_interruptions.unwrap_or(true),
                self.tts_events.clone(),
            )
        }) {
            Ok(response) => response,
            Err(error) => {
                let error = Error::from(error);
                return self
                    .error(start_failure_code(&error), error.message(), generation)
                    .await;
            }
        };
        if !supersedes.is_empty() {
            self.terminate("superseded", generation).await?;
        }
        if let Some(playout) = &self.playout {
            playout.begin(&response.id.response);
        }
        self.emit(Event::ResponseCreated(wire::ConversationResponseCreated {
            response_id: response.id.response.clone(),
            generation_id: response.id.generation.clone(),
            output: Some(response.output.clone().into()),
            supersedes_generation_id: command.supersedes_generation_id,
        }))
        .await?;
        self.response = Some(response);
        if !generation.is_empty() {
            self.generations.insert(generation.clone());
        }
        self.transition(State::Thinking).await
    }
}

/// The error code for a reply whose synthesis could not open.
fn start_failure_code(error: &Error) -> &'static str {
    match error {
        Error::Busy(_) => "response_busy",
        Error::Invalid(_) | Error::NotFound(_) | Error::Conflict(_) => "command_invalid",
        Error::Deadline(_) | Error::Closed(_) | Error::Unavailable(_) | Error::Internal(_) => {
            "response_failed"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reply_open_failures_keep_their_error_codes() {
        for (error, code) in [
            (vox_tts::Error::Busy, "response_busy"),
            (vox_tts::Error::Closed, "response_failed"),
            (vox_tts::Error::Cancelled, "response_failed"),
            (
                vox_tts::Error::WorkerInterrupted("restart".into()),
                "response_failed",
            ),
            (
                vox_tts::Error::WorkerUnavailable("starting".into()),
                "response_failed",
            ),
            (vox_tts::Error::Model("resampler".into()), "response_failed"),
            (vox_tts::Error::Invalid("voice"), "command_invalid"),
            (vox_tts::Error::Unsupported("speed"), "command_invalid"),
            (vox_tts::Error::Rejected("text".into()), "command_invalid"),
        ] {
            assert_eq!(start_failure_code(&Error::from(error)), code);
        }
    }
}
