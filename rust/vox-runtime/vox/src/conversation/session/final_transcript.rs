//! Completing the user's turn into its final transcript, enriched with
//! with speech context when it finishes within the live budget.

use std::{
    future::{pending, Future},
    pin::Pin,
};

use sync_wrapper::SyncWrapper;

use super::Session;
use crate::{
    conversation::{
        error::Error,
        events::{milliseconds, State},
        reply,
        turn::TurnText,
    },
    grpc::wire::{self, converse_server_message::Msg as Event},
    speech::{timestamps::Word, LiveMetadata},
    speech_context,
};

/// A final transcript waiting for its speech context.
pub(super) struct PendingTranscript {
    final_text: wire::ConversationTranscriptDone,
    capture_context: bool,
    analysis: SyncWrapper<Pin<Box<dyn Future<Output = LiveMetadata> + Send>>>,
}

impl PendingTranscript {
    fn new(
        final_text: wire::ConversationTranscriptDone,
        context: Option<speech_context::Pending>,
        capture_context: bool,
    ) -> Self {
        Self {
            final_text,
            capture_context,
            analysis: SyncWrapper::new(Box::pin(LiveMetadata::resolve(context, capture_context))),
        }
    }

    /// The metadata of `transcript` once analysis finishes; never resolves
    /// without a pending transcript.
    pub(super) async fn ready(transcript: Option<&mut Self>) -> LiveMetadata {
        let Some(transcript) = transcript else {
            return pending().await;
        };
        transcript.analysis.get_mut().as_mut().await
    }

    fn into_unenriched(self) -> wire::ConversationTranscriptDone {
        let metadata = LiveMetadata::unavailable(self.capture_context);
        self.finish(metadata)
    }

    /// The final transcript carrying `metadata`.
    pub(super) fn finish(self, metadata: LiveMetadata) -> wire::ConversationTranscriptDone {
        let mut transcript = self.final_text;
        transcript.speech_context = metadata.context;
        transcript
    }
}

impl Session {
    /// Ends the user's turn at `end_sample`: confirms or rejects an
    /// interruption candidate, then publishes the final transcript, or starts
    /// its enrichment.
    pub(super) async fn finish_turn(&mut self, end_sample: u64) -> Result<(), Error> {
        if self.reply.is_active()
            || self.turn.retired_reply.is_some()
            || self.turn.text.is_empty()
            || self
                .turn
                .preview
                .is_some_and(|preview| preview.end_sample != end_sample)
        {
            self.revoke_preview().await?;
        }
        let turn = std::mem::take(&mut self.turn);
        if self.reply.is_active() {
            if self.reply.is_interrupted_by(&turn.text) {
                self.reply
                    .confirm_interruption(&mut self.client, &turn.text)
                    .await?;
            } else {
                let reason = if turn.text.is_empty() {
                    "empty_transcript"
                } else {
                    "insufficient_transcript_evidence"
                };
                self.reply.reject_candidate(&self.client, reason).await?;
                return Ok(());
            }
        }
        if turn
            .retired_reply
            .as_ref()
            .is_some_and(|retired| !reply::strong_non_echo(&turn.text, retired))
        {
            return self.client.transition(State::Idle).await;
        }
        if turn.text.is_empty() {
            return self.client.transition(State::Idle).await;
        }
        self.reply.flush_spoken_history(&self.client).await?;
        self.deliver_final_transcript(turn, end_sample).await
    }

    async fn deliver_final_transcript(
        &mut self,
        turn: TurnText,
        end_sample: u64,
    ) -> Result<(), Error> {
        let final_text = wire::ConversationTranscriptDone {
            transcript: turn.text,
            language: self.settings.language.clone(),
            words: turn.words.into_iter().map(Word::into_wire).collect(),
            start_ms: milliseconds(turn.first_sample.unwrap_or(end_sample)),
            end_ms: milliseconds(end_sample),
            eou_probability: turn.probability,
            preview_id: turn.preview.map(|preview| preview.id),
            ..Default::default()
        };
        let capture_context = self.settings.recognition.capture_context;
        if let Some(older) = self.pending_transcript.take() {
            let transcript = older.into_unenriched();
            self.publish_final_transcript(transcript).await?;
        }
        let context = self
            .vox
            .speech_context
            .as_ref()
            .filter(|_| capture_context)
            .map(|analyzer| analyzer.submit_live(turn.context_audio));
        if !capture_context {
            return self.publish_final_transcript(final_text).await;
        }
        self.pending_transcript =
            Some(PendingTranscript::new(final_text, context, capture_context));
        Ok(())
    }

    /// Publishes a final transcript and, once no turn or reply is active,
    /// moves to `thinking`.
    pub(super) async fn publish_final_transcript(
        &mut self,
        final_text: wire::ConversationTranscriptDone,
    ) -> Result<(), Error> {
        self.client.emit(Event::TranscriptDone(final_text)).await?;
        if !self.turn.is_in_progress() && !self.reply.is_active() {
            self.client.transition(State::Thinking).await?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn taking_an_older_pending_final_does_not_wait_for_context() {
        for capture_context in [false, true] {
            let transcript = PendingTranscript {
                final_text: wire::ConversationTranscriptDone {
                    transcript: "Keep the original turn.".into(),
                    language: "en".into(),
                    preview_id: Some(5),
                    ..Default::default()
                },
                capture_context,
                analysis: SyncWrapper::new(Box::pin(async {
                    panic!("discarded analysis must not be polled")
                })),
            }
            .into_unenriched();
            assert_eq!(transcript.transcript, "Keep the original turn.");
            assert_eq!(transcript.preview_id, Some(5));
            assert!(transcript.entities.is_empty() && transcript.topics.is_empty());
            assert_eq!(transcript.speech_context.map(crate::grpc::struct_json), capture_context.then(|| serde_json::json!({"schema_version":2,"status":"failed","unavailable":["speaker","sounds"]})));
        }
    }
}
