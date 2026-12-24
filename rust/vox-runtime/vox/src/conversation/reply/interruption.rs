//! Interruption candidates of the active reply: holding it for user speech,
//! judging the evidence that arrives, and confirming or rejecting the hold.

use tokio::time::Instant;
use vox_stt::{EvidenceRequest, EvidenceSource};

use super::{response::EarlyEvidence, Reply};
use crate::{
    conversation::{
        error::Error,
        events::{Client, State},
    },
    grpc::wire::{self, converse_server_message::Msg as Event},
};

impl Reply {
    /// Holds the active reply for user speech that started at `sample`,
    /// continuing a held candidate when its speech resumed and otherwise
    /// replacing it with a new one that suspends the reply's audio.
    pub(in crate::conversation) async fn hold_for_speech(
        &mut self,
        client: &Client,
        sample: u64,
    ) -> Result<(), Error> {
        if let Some(request) = self
            .active
            .as_mut()
            .and_then(|response| response.continue_held_candidate(sample))
        {
            self.request_evidence(request);
            return Ok(());
        }
        self.reject_candidate(client, "speech_resumed").await?;
        let Some(response) = &mut self.active else {
            return Ok(());
        };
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
            self.request_evidence(request);
            client
                .emit(Event::AudioSuspend(wire::ConversationAudioSuspend {
                    response_id: id.response,
                    generation_id: id.generation,
                    candidate_id: request.candidate_id,
                }))
                .await?;
        }
        Ok(())
    }

    /// Records that the candidate's speech stopped at `sample`.
    pub(in crate::conversation) fn speech_stopped(&mut self, sample: u64) {
        if let Some(candidate) = self
            .active
            .as_mut()
            .and_then(|response| response.candidate.as_mut())
        {
            candidate.stop_speech(sample);
        }
    }

    /// Judges early transcript `text` that recognition produced for
    /// `request`: confirms the interruption, releases an echo, or keeps
    /// waiting.
    pub(in crate::conversation) async fn interruption_evidence(
        &mut self,
        client: &mut Client,
        request: EvidenceRequest,
        source: EvidenceSource,
        text: String,
    ) -> Result<(), Error> {
        if !self.evidence.accepts(request) {
            return Ok(());
        }
        let evidence = self
            .active
            .as_mut()
            .map_or(EarlyEvidence::Pending, |response| {
                response.observe_interruption_evidence(request, source, &text)
            });
        if let Some(response) = self.active.as_ref().filter(|_| self.trace_interruption) {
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
            EarlyEvidence::Confirm => self.confirm_interruption(client, &text).await,
            EarlyEvidence::Echo => {
                self.evidence.request(None);
                self.resume_candidate_audio(client).await
            }
            EarlyEvidence::Pending | EarlyEvidence::TentativeSpeech => Ok(()),
        }
    }

    /// Whether the user's completed turn `transcript` confirms the held
    /// candidate as an interruption rather than an echo of the reply.
    pub(in crate::conversation) fn is_interrupted_by(&self, transcript: &str) -> bool {
        self.active.as_ref().is_some_and(|response| {
            response.candidate.is_some() && response.has_evidence(transcript)
        })
    }

    /// Reports the interruption and stops the active reply.
    pub(in crate::conversation) async fn confirm_interruption(
        &mut self,
        client: &mut Client,
        transcript: &str,
    ) -> Result<(), Error> {
        let Some(response) = &self.active else {
            return Ok(());
        };
        let id = response.id.clone();
        client
            .emit(Event::InterruptionDetected(
                wire::ConversationInterruptionDetected {
                    response_id: id.response,
                    generation_id: id.generation,
                    partial_transcript: transcript.into(),
                    vad_active_ms: self.vad_active_ms(),
                },
            ))
            .await?;
        self.terminate(client, "interrupted", "").await?;
        client.transition(State::Interrupted).await
    }

    fn vad_active_ms(&self) -> u32 {
        self.active
            .as_ref()
            .and_then(|response| response.candidate.as_ref())
            .map_or(0, |candidate| candidate.speech_duration_ms(Instant::now()))
    }

    fn request_evidence(&self, request: EvidenceRequest) {
        if self.partial_interrupts {
            self.evidence.request(Some(request));
        }
    }

    /// Releases a held reply's audio and reports `response.audio.resume`.
    pub(in crate::conversation) async fn resume_candidate_audio(
        &mut self,
        client: &Client,
    ) -> Result<(), Error> {
        let Some(response) = &mut self.active else {
            return Ok(());
        };
        let Some(candidate_id) = response.release_hold() else {
            return Ok(());
        };
        let id = response.id.clone();
        client
            .emit(Event::AudioResume(wire::ConversationAudioResume {
                response_id: id.response,
                generation_id: id.generation,
                candidate_id,
            }))
            .await
    }

    /// Stops interruption evidence for the turn recognition gave up on, then
    /// rejects any held candidate for `reason`.
    pub(in crate::conversation) async fn abandon_candidate(
        &mut self,
        client: &Client,
        reason: &str,
    ) -> Result<(), Error> {
        self.evidence.request(None);
        self.reject_candidate(client, reason).await
    }

    /// Drops the reply's interruption candidate as a false positive for `reason`.
    pub(in crate::conversation) async fn reject_candidate(
        &mut self,
        client: &Client,
        reason: &str,
    ) -> Result<(), Error> {
        let elapsed = self.vad_active_ms();
        self.resume_candidate_audio(client).await?;
        let Some(response) = self
            .active
            .as_mut()
            .filter(|response| response.candidate.is_some())
        else {
            return Ok(());
        };
        response.candidate = None;
        self.evidence.request(None);
        let id = response.id.clone();
        client
            .emit(Event::InterruptionFalsePositive(
                wire::ConversationInterruptionFalsePositive {
                    response_id: id.response,
                    generation_id: id.generation,
                    vad_active_ms: elapsed,
                    reason: reason.into(),
                    partial_transcript: String::new(),
                },
            ))
            .await
    }
}
