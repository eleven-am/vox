//! Holding a reply's audio for an interruption candidate and judging the
//! candidate against the reply's audible text.

use tokio::time::Instant;
use vox_stt::{EvidenceRequest, EvidenceSource};

use super::{
    candidate::Candidate,
    evidence::{strong_non_echo, words, EarlyEvidence},
    Response,
};

impl Response {
    /// Holds this reply for new user speech; returns whether a hold began.
    pub(in crate::conversation::reply) fn begin_candidate(
        &mut self,
        request: EvidenceRequest,
    ) -> bool {
        if self.candidate.is_some() || !self.interruptible {
            return false;
        }
        self.candidate = Some(Candidate::new(request, Instant::now()));
        true
    }

    /// Continues the held candidate for speech that resumed at `sample`.
    pub(in crate::conversation::reply) fn continue_held_candidate(
        &mut self,
        sample: u64,
    ) -> Option<EvidenceRequest> {
        if !self.interruptible {
            return None;
        }
        self.candidate
            .as_mut()?
            .continue_speech(sample, Instant::now())
    }

    /// Whether `text` is evidence of an interruption rather than an echo of
    /// the reply audio sent so far.
    pub(in crate::conversation::reply) fn has_evidence(&self, text: &str) -> bool {
        strong_non_echo(text, echo_reference(self.sequence, &self.generated))
    }

    /// Judges early transcript `text` for the candidate `request` asked about.
    pub(in crate::conversation::reply) fn observe_interruption_evidence(
        &mut self,
        request: EvidenceRequest,
        source: EvidenceSource,
        text: &str,
    ) -> EarlyEvidence {
        let echo_reference = echo_reference(self.sequence, &self.generated);
        let Some(candidate) = self
            .candidate
            .as_mut()
            .filter(|candidate| candidate.is_for(request))
        else {
            return EarlyEvidence::Pending;
        };
        let heard = words(text);
        let reference = words(echo_reference);
        candidate.observe_evidence(source, &heard, &reference, Instant::now())
    }

    /// Takes the reply text the user may have heard, if any audio was sent.
    pub(in crate::conversation::reply) fn take_echo_reference(&mut self) -> Option<String> {
        (!echo_reference(self.sequence, &self.generated).is_empty())
            .then(|| std::mem::take(&mut self.generated))
    }

    /// Releases the candidate's hold; returns its id if the reply was held.
    pub(in crate::conversation::reply) fn release_hold(&mut self) -> Option<u64> {
        let candidate_id = self.candidate.as_mut()?.release()?;
        self.next_audio = self.next_audio.max(Instant::now());
        Some(candidate_id)
    }
}

fn echo_reference(sequence: u32, generated: &str) -> &str {
    if sequence == 0 {
        ""
    } else {
        generated
    }
}
