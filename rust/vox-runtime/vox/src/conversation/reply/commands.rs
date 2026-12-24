//! The reply commands after `response.start`: delta, commit, cancel and
//! replace, and how they match the active generation.

use super::Reply;
use crate::{
    conversation::{
        error::Error,
        events::{Client, State},
    },
    grpc::wire::{self, converse_server_message::Msg as Event},
};

const MAX_REPLACEMENT_BYTES: usize = 4096;

impl Reply {
    /// Queues reply text for the matching generation, and applies its
    /// interruption switch.
    pub(in crate::conversation) async fn delta(
        &mut self,
        client: &Client,
        command: wire::ConversationResponseDelta,
    ) -> Result<(), Error> {
        if !self.matches_generation(&command.generation_id) {
            return self.no_match(client, &command.generation_id).await;
        }
        let Some(response) = self.active.as_mut() else {
            return Ok(());
        };
        if let Err(error) = response.delta(command.delta) {
            return client
                .error("command_invalid", error, &command.generation_id)
                .await;
        }
        if let Some(allowed) = command.allow_interruptions {
            response.interruptible = self.allow_interruptions && allowed;
            if !response.interruptible {
                self.reject_candidate(client, "response_uninterruptible")
                    .await?;
            }
        }
        Ok(())
    }

    /// Commits the matching generation's text.
    pub(in crate::conversation) async fn commit(
        &mut self,
        client: &Client,
        generation: &str,
    ) -> Result<(), Error> {
        if self.active.is_none() && generation.is_empty() {
            return Ok(());
        }
        if !self.matches_generation(generation) {
            return self.no_match(client, generation).await;
        }
        self.commit_active(client).await
    }

    /// Commits the active reply's text, reporting `response.committed` once.
    pub(in crate::conversation) async fn commit_active(
        &mut self,
        client: &Client,
    ) -> Result<(), Error> {
        let Some(response) = self.active.as_mut() else {
            return Ok(());
        };
        let id = response.id.clone();
        if response.commit() {
            client
                .emit(Event::ResponseCommitted(
                    wire::ConversationResponseCommitted {
                        response_id: id.response,
                        generation_id: id.generation,
                    },
                ))
                .await?;
        }
        Ok(())
    }

    /// Cancels the matching generation at the client's request, then reports
    /// `idle`, the state without a reply.
    pub(in crate::conversation) async fn cancel(
        &mut self,
        client: &mut Client,
        generation: &str,
        idle: State,
    ) -> Result<(), Error> {
        if self.active.is_none() && generation.is_empty() {
            return Ok(());
        }
        if !self.matches_generation(generation) {
            return self.no_match(client, generation).await;
        }
        self.terminate(client, "client_cancelled", "").await?;
        client.transition(idle).await
    }

    /// Replaces the active reply with `command.text` as one committed reply;
    /// while `user_turn_open`, the replacement is rejected as premature.
    pub(in crate::conversation) async fn replace(
        &mut self,
        client: &mut Client,
        command: wire::ConversationResponseReplaceText,
        user_turn_open: bool,
    ) -> Result<(), Error> {
        if command.text.trim().is_empty() || command.text.len() > MAX_REPLACEMENT_BYTES {
            return client
                .error(
                    "command_invalid",
                    "expected replacement text of at most 4 KiB",
                    "",
                )
                .await;
        }
        if self.reject_before_final(client, "", user_turn_open).await? {
            return Ok(());
        }
        let supersedes_generation_id = self
            .active
            .as_ref()
            .map(|response| response.id.generation.clone())
            .unwrap_or_default();
        let generation_id = if supersedes_generation_id.is_empty() {
            if self.active.is_some() {
                self.terminate(client, "client_cancelled", "").await?;
            }
            String::new()
        } else {
            format!("replace_{}", uuid::Uuid::new_v4())
        };
        self.start(
            client,
            wire::ConversationResponseStart {
                allow_interruptions: command.allow_interruptions,
                generation_id: generation_id.clone(),
                supersedes_generation_id,
                ..Default::default()
            },
            user_turn_open,
        )
        .await?;
        if !self.matches_generation(&generation_id) {
            return Ok(());
        }
        self.delta(
            client,
            wire::ConversationResponseDelta {
                delta: command.text,
                generation_id: generation_id.clone(),
                ..Default::default()
            },
        )
        .await?;
        self.commit(client, &generation_id).await
    }

    /// Rejects a reply while `user_turn_open`, the user's turn being open or
    /// its final pending; returns whether it was rejected.
    pub(super) async fn reject_before_final(
        &self,
        client: &Client,
        generation: &str,
        user_turn_open: bool,
    ) -> Result<bool, Error> {
        if !user_turn_open {
            return Ok(false);
        }
        client
            .error(
                "response_rejected_user_speech",
                "user turn is still open",
                generation,
            )
            .await?;
        Ok(true)
    }

    /// Whether `generation` names the active reply; an empty generation
    /// matches any active reply.
    fn matches_generation(&self, generation: &str) -> bool {
        self.active.as_ref().is_some_and(|response| {
            generation.is_empty()
                || response.id.generation == generation
                || (response.id.generation.is_empty() && response.id.response == generation)
        })
    }

    async fn no_match(&self, client: &Client, generation: &str) -> Result<(), Error> {
        if generation.is_empty() {
            client
                .error("command_invalid", "no active response", generation)
                .await
        } else {
            client
                .error(
                    "response_stale_generation",
                    "stale response generation",
                    generation,
                )
                .await
        }
    }
}
