//! The reply commands after `response.start`: delta, commit, cancel and
//! replace, and how they match the active generation.

use super::{error::Error, session::Session};
use crate::grpc::wire::{self, converse_server_message::Msg as Event};

const MAX_REPLACEMENT_BYTES: usize = 4096;

impl Session {
    /// Queues reply text for the matching generation, and applies its
    /// interruption switch.
    pub(super) async fn delta(
        &mut self,
        command: wire::ConversationResponseDelta,
    ) -> Result<(), Error> {
        if !self.matches_generation(&command.generation_id) {
            return self.no_match(&command.generation_id).await;
        }
        let Some(response) = self.response.as_mut() else {
            return Ok(());
        };
        if let Err(error) = response.delta(command.delta) {
            return self
                .error("command_invalid", error, &command.generation_id)
                .await;
        }
        if let Some(allowed) = command.allow_interruptions {
            response.interruptible = self.settings.allow_interruptions && allowed;
            if !response.interruptible {
                self.reject_candidate("response_uninterruptible").await?;
            }
        }
        Ok(())
    }

    /// Commits the matching generation's text.
    pub(super) async fn commit(&mut self, generation: &str) -> Result<(), Error> {
        if self.response.is_none() && generation.is_empty() {
            return Ok(());
        }
        if !self.matches_generation(generation) {
            return self.no_match(generation).await;
        }
        self.commit_active().await
    }

    /// Commits the active reply's text, reporting `response.committed` once.
    pub(super) async fn commit_active(&mut self) -> Result<(), Error> {
        let Some(response) = self.response.as_mut() else {
            return Ok(());
        };
        let id = response.id.clone();
        if response.commit() {
            self.emit(Event::ResponseCommitted(
                wire::ConversationResponseCommitted {
                    response_id: id.response,
                    generation_id: id.generation,
                },
            ))
            .await?;
        }
        Ok(())
    }

    /// Cancels the matching generation at the client's request.
    pub(super) async fn cancel(&mut self, generation: &str) -> Result<(), Error> {
        if self.response.is_none() && generation.is_empty() {
            return Ok(());
        }
        if !self.matches_generation(generation) {
            return self.no_match(generation).await;
        }
        self.terminate("client_cancelled", "").await?;
        self.transition(self.turn.idle_state()).await
    }

    /// Replaces the active reply with `command.text` as one committed reply.
    pub(super) async fn replace(
        &mut self,
        command: wire::ConversationResponseReplaceText,
    ) -> Result<(), Error> {
        if command.text.trim().is_empty() || command.text.len() > MAX_REPLACEMENT_BYTES {
            return self
                .error(
                    "command_invalid",
                    "expected replacement text of at most 4 KiB",
                    "",
                )
                .await;
        }
        if self.reject_response_before_final("").await? {
            return Ok(());
        }
        let supersedes_generation_id = self
            .response
            .as_ref()
            .map(|response| response.id.generation.clone())
            .unwrap_or_default();
        let generation_id = if supersedes_generation_id.is_empty() {
            if self.response.is_some() {
                self.terminate("client_cancelled", "").await?;
            }
            String::new()
        } else {
            format!("replace_{}", uuid::Uuid::new_v4())
        };
        self.start(wire::ConversationResponseStart {
            allow_interruptions: command.allow_interruptions,
            generation_id: generation_id.clone(),
            supersedes_generation_id,
            ..Default::default()
        })
        .await?;
        if !self.matches_generation(&generation_id) {
            return Ok(());
        }
        self.delta(wire::ConversationResponseDelta {
            delta: command.text,
            generation_id: generation_id.clone(),
            ..Default::default()
        })
        .await?;
        self.commit(&generation_id).await
    }

    /// Rejects a reply while the user's turn is open or its final is pending;
    /// returns whether it was rejected.
    pub(super) async fn reject_response_before_final(
        &self,
        generation: &str,
    ) -> Result<bool, Error> {
        if !self.turn.is_in_progress() && self.pending_transcript.is_none() {
            return Ok(false);
        }
        self.error(
            "response_rejected_user_speech",
            "user turn is still open",
            generation,
        )
        .await?;
        Ok(true)
    }

    /// Whether `generation` names the active reply; an empty generation
    /// matches any active reply.
    pub(super) fn matches_generation(&self, generation: &str) -> bool {
        self.response.as_ref().is_some_and(|response| {
            generation.is_empty()
                || response.id.generation == generation
                || (response.id.generation.is_empty() && response.id.response == generation)
        })
    }

    async fn no_match(&self, generation: &str) -> Result<(), Error> {
        if generation.is_empty() {
            self.error("command_invalid", "no active response", generation)
                .await
        } else {
            self.error(
                "response_stale_generation",
                "stale response generation",
                generation,
            )
            .await
        }
    }
}
