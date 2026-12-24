//! Turning recognition events into turn state and previews, and passing the
//! user's speech to the replies' interruption candidates.

use vox_stt::{LiveEvent, TranscriptSegment};

use super::Session;
use crate::{
    conversation::{
        error::Error,
        events::{milliseconds, State},
        settings,
        turn::{TurnPreview, TurnText},
    },
    grpc::wire::{self, converse_server_message::Msg as Event},
};

impl Session {
    /// Applies one recognition event to the session.
    pub(super) async fn speech(&mut self, event: LiveEvent) -> Result<(), Error> {
        match event {
            LiveEvent::SpeechStarted { sample } => self.speech_started(sample).await,
            LiveEvent::SpeechStopped { sample } => {
                self.reply.speech_stopped(sample);
                self.client
                    .emit(Event::SpeechStopped(wire::ConversationSpeechStopped {
                        timestamp_ms: milliseconds(sample),
                    }))
                    .await
            }
            LiveEvent::InterruptionEvidence {
                request,
                source,
                text,
            } => {
                self.reply
                    .interruption_evidence(&mut self.client, request, source, text)
                    .await
            }
            LiveEvent::EndpointScored {
                probability,
                end_sample,
                complete,
            } => {
                if complete {
                    self.turn.probability = Some(probability);
                }
                self.client
                    .emit(Event::TurnEouPredicted(
                        wire::ConversationTurnEouPredicted {
                            probability,
                            threshold: vox_stt::ENDPOINT_COMPLETION_THRESHOLD,
                            decision: if complete { "complete" } else { "incomplete" }.into(),
                            action: if complete { "commit" } else { "wait" }.into(),
                            delay_ms: 0,
                            turn_detector: settings::TURN_DETECTOR.into(),
                            start_ms: milliseconds(self.turn.speech_start.unwrap_or(end_sample)),
                            end_ms: milliseconds(end_sample),
                        },
                    ))
                    .await
            }
            LiveEvent::TurnPreview { id, segment } => self.offer_preview(id, segment).await,
            LiveEvent::Transcript(segment) => self.turn.append(segment),
            LiveEvent::StreamPartial { .. } => Ok(()),
            LiveEvent::ContextAudio(audio) => {
                self.turn.context_audio = Some(audio);
                Ok(())
            }
            LiveEvent::UtteranceCompleted { end_sample } => self.finish_turn(end_sample).await,
            LiveEvent::UtteranceDiscarded => self.discard_unrecognized_turn().await,
        }
    }

    async fn discard_unrecognized_turn(&mut self) -> Result<(), Error> {
        self.revoke_preview().await?;
        self.turn = TurnText::default();
        self.reply
            .abandon_candidate(&self.client, "transcription_unavailable")
            .await?;
        if !self.reply.is_active() {
            self.client.transition(State::Idle).await?;
        }
        self.client
            .error(
                "transcription_unavailable",
                "Transcription of this turn failed. Please repeat your turn.",
                "",
            )
            .await
    }

    async fn speech_started(&mut self, sample: u64) -> Result<(), Error> {
        self.revoke_preview().await?;
        self.turn.speech_start.get_or_insert(sample);
        self.client
            .emit(Event::SpeechStarted(wire::ConversationSpeechStarted {
                timestamp_ms: milliseconds(sample),
            }))
            .await?;
        if self.reply.is_active() {
            self.reply.hold_for_speech(&self.client, sample).await
        } else {
            self.client.transition(State::Listening).await
        }
    }

    async fn offer_preview(&mut self, id: u64, segment: TranscriptSegment) -> Result<(), Error> {
        if self.reply.is_active() || self.turn.retired_reply.is_some() {
            return Ok(());
        }
        self.revoke_preview().await?;
        let event = Event::TurnPreview(wire::ConversationTurnPreview {
            preview_id: id,
            transcript: segment.text.trim().to_owned(),
            start_ms: milliseconds(segment.start_sample),
            end_ms: milliseconds(segment.end_sample),
        });
        if self.client.offer(event)? {
            self.turn.preview = Some(TurnPreview {
                id,
                end_sample: segment.end_sample,
            });
        }
        Ok(())
    }

    /// Withdraws the turn's preview, if one was offered.
    pub(super) async fn revoke_preview(&mut self) -> Result<(), Error> {
        if let Some(preview) = self.turn.preview.take() {
            self.client
                .emit(Event::TurnPreviewRevoked(
                    wire::ConversationTurnPreviewRevoked {
                        preview_id: preview.id,
                    },
                ))
                .await?;
        }
        Ok(())
    }
}
