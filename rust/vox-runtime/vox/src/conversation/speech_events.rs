//! Turning recognition events into turn state, previews and interruption
//! candidates.

use tokio::{sync::mpsc, time::Instant};
use vox_stt::{EvidenceRequest, LiveEvent, TranscriptSegment};

use super::{
    error::Error,
    events::milliseconds,
    response::EarlyEvidence,
    session::{Session, State},
    settings,
    turn::{TurnPreview, TurnText},
};
use crate::grpc::wire::{self, converse_server_message::Msg as Event};

impl Session {
    /// Applies one recognition event to the session.
    pub(super) async fn speech(&mut self, event: LiveEvent) -> Result<(), Error> {
        match event {
            LiveEvent::SpeechStarted { sample } => self.speech_started(sample).await,
            LiveEvent::SpeechStopped { sample } => {
                if let Some(candidate) = self
                    .response
                    .as_mut()
                    .and_then(|response| response.candidate.as_mut())
                {
                    candidate.stop_speech(sample);
                }
                self.emit(Event::SpeechStopped(wire::ConversationSpeechStopped {
                    timestamp_ms: milliseconds(sample),
                }))
                .await
            }
            LiveEvent::InterruptionEvidence {
                request,
                source,
                text,
            } => {
                if !self.evidence.accepts(request) {
                    return Ok(());
                }
                let evidence = self
                    .response
                    .as_mut()
                    .map_or(EarlyEvidence::Pending, |response| {
                        response.observe_interruption_evidence(request, source, &text)
                    });
                if let Some(response) = self.response.as_ref().filter(|_| self.trace_interruption) {
                    if let Some(candidate) = &response.candidate {
                        let now = Instant::now();
                        let age_ms = candidate.hold_age(now).as_millis();
                        let remaining_ms = candidate
                            .deadline()
                            .map(|deadline| deadline.saturating_duration_since(now).as_millis());
                        tracing::info!("VOX_INTERRUPTION_EVIDENCE response={} candidate={} source={source:?} decision={evidence:?} age_ms={age_ms} remaining_ms={remaining_ms:?}", response.id.response, request.candidate_id);
                    }
                }
                match evidence {
                    EarlyEvidence::Confirm => self.confirm_interruption(&text).await,
                    EarlyEvidence::Echo => {
                        self.evidence.request(None);
                        self.resume_candidate_audio().await
                    }
                    EarlyEvidence::Pending | EarlyEvidence::TentativeSpeech => Ok(()),
                }
            }
            LiveEvent::EndpointScored {
                probability,
                end_sample,
                complete,
            } => {
                if complete {
                    self.turn.probability = Some(probability);
                }
                self.emit(Event::TurnEouPredicted(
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
        self.evidence.request(None);
        self.reject_candidate("transcription_unavailable").await?;
        if self.response.is_none() {
            self.transition(State::Idle).await?;
        }
        self.error(
            "transcription_unavailable",
            "Transcription of this turn failed. Please repeat your turn.",
            "",
        )
        .await
    }

    async fn speech_started(&mut self, sample: u64) -> Result<(), Error> {
        self.revoke_preview().await?;
        self.turn.speech_start.get_or_insert(sample);
        self.emit(Event::SpeechStarted(wire::ConversationSpeechStarted {
            timestamp_ms: milliseconds(sample),
        }))
        .await?;
        if let Some(request) = self
            .response
            .as_mut()
            .and_then(|response| response.continue_held_candidate(sample))
        {
            self.request_interruption_evidence(request);
            return Ok(());
        }
        self.reject_candidate("speech_resumed").await?;
        if let Some(response) = &mut self.response {
            self.next_candidate = self
                .next_candidate
                .checked_add(1)
                .ok_or_else(|| Error::Busy("interruption candidate identity exhausted".into()))?;
            let request = EvidenceRequest {
                speech_start: sample,
                candidate_id: self.next_candidate,
            };
            if response.begin_candidate(request) {
                let id = response.id.clone();
                self.request_interruption_evidence(request);
                self.emit(Event::AudioSuspend(wire::ConversationAudioSuspend {
                    response_id: id.response,
                    generation_id: id.generation,
                    candidate_id: request.candidate_id,
                }))
                .await?;
            }
        } else {
            self.transition(State::Listening).await?;
        }
        Ok(())
    }

    fn request_interruption_evidence(&self, request: EvidenceRequest) {
        if self.settings.partial_interrupts {
            self.evidence.request(Some(request));
        }
    }

    async fn offer_preview(&mut self, id: u64, segment: TranscriptSegment) -> Result<(), Error> {
        if self.response.is_some() || self.turn.retired_reply.is_some() {
            return Ok(());
        }
        self.revoke_preview().await?;
        let event = Event::TurnPreview(wire::ConversationTurnPreview {
            preview_id: id,
            transcript: segment.text.trim().to_owned(),
            start_ms: milliseconds(segment.start_sample),
            end_ms: milliseconds(segment.end_sample),
        });
        match self.output.try_send(event) {
            Ok(()) => {
                self.turn.preview = Some(TurnPreview {
                    id,
                    end_sample: segment.end_sample,
                });
                Ok(())
            }
            Err(mpsc::error::TrySendError::Full(_)) => Ok(()),
            Err(mpsc::error::TrySendError::Closed(_)) => {
                Err(Error::Closed("conversation client disconnected".into()))
            }
        }
    }

    /// Withdraws the turn's preview, if one was offered.
    pub(super) async fn revoke_preview(&mut self) -> Result<(), Error> {
        if let Some(preview) = self.turn.preview.take() {
            self.emit(Event::TurnPreviewRevoked(
                wire::ConversationTurnPreviewRevoked {
                    preview_id: preview.id,
                },
            ))
            .await?;
        }
        Ok(())
    }
}
