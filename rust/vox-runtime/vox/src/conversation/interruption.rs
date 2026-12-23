//! Confirming or rejecting a held interruption candidate of the active reply.

use tokio::time::Instant;

use super::{
    error::Error,
    session::{Session, State},
};
use crate::grpc::wire::{self, converse_server_message::Msg as Event};

impl Session {
    /// Reports the interruption and stops the active reply.
    pub(super) async fn confirm_interruption(&mut self, transcript: &str) -> Result<(), Error> {
        let Some(response) = &self.response else {
            return Ok(());
        };
        let id = response.id.clone();
        self.emit(Event::InterruptionDetected(
            wire::ConversationInterruptionDetected {
                response_id: id.response,
                generation_id: id.generation,
                partial_transcript: transcript.into(),
                vad_active_ms: self.vad_active_ms(),
            },
        ))
        .await?;
        self.terminate("interrupted", "").await?;
        self.transition(State::Interrupted).await
    }

    fn vad_active_ms(&self) -> u32 {
        self.response
            .as_ref()
            .and_then(|response| response.candidate.as_ref())
            .map_or(0, |candidate| candidate.speech_duration_ms(Instant::now()))
    }

    /// Releases a held reply's audio and reports `response.audio.resume`.
    pub(super) async fn resume_candidate_audio(&mut self) -> Result<(), Error> {
        let Some(response) = &mut self.response else {
            return Ok(());
        };
        let Some(candidate_id) = response.release_hold() else {
            return Ok(());
        };
        let id = response.id.clone();
        self.emit(Event::AudioResume(wire::ConversationAudioResume {
            response_id: id.response,
            generation_id: id.generation,
            candidate_id,
        }))
        .await
    }

    /// Drops the reply's interruption candidate as a false positive for `reason`.
    pub(super) async fn reject_candidate(&mut self, reason: &str) -> Result<(), Error> {
        let elapsed = self.vad_active_ms();
        self.resume_candidate_audio().await?;
        let Some(response) = self
            .response
            .as_mut()
            .filter(|response| response.candidate.is_some())
        else {
            return Ok(());
        };
        response.candidate = None;
        self.evidence.request(None);
        let id = response.id.clone();
        self.emit(Event::InterruptionFalsePositive(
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
