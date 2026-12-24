//! A held interruption candidate: user speech during a reply whose audio is
//! suspended until early transcript evidence confirms or releases it.

use std::time::Duration;

use tokio::time::Instant;
use vox_stt::{EvidenceRequest, EvidenceSource};

use super::evidence::{classify_early_evidence, tentative_word, EarlyEvidence};
use crate::conversation::events::milliseconds;

/// How long a reply is held for interruption evidence by default.
pub(super) const EVIDENCE_DEADLINE: Duration = Duration::from_millis(1000);
/// The hold while speech continues after an opening word that needs a retry.
pub(super) const OPENING_RETRY_DEADLINE: Duration = Duration::from_millis(1200);
/// The hold once a tentative word shows the user is speaking.
pub(super) const SPEECH_EVIDENCE_DEADLINE: Duration = Duration::from_millis(2400);

/// User speech that may interrupt the active reply, and how long the reply's
/// audio stays held while evidence arrives.
pub(in crate::conversation::reply) struct Candidate {
    hold_started: Instant,
    has_tentative_speech: bool,
    opening_word: Option<String>,
    evidence: EvidenceRequest,
    speech_started: Instant,
    speech_end: Option<u64>,
    held: bool,
}

impl Candidate {
    /// Holds the reply for the speech `evidence` describes, starting at `now`.
    pub(super) fn new(evidence: EvidenceRequest, now: Instant) -> Self {
        Self {
            hold_started: now,
            has_tentative_speech: false,
            opening_word: None,
            evidence,
            speech_started: now,
            speech_end: None,
            held: true,
        }
    }

    /// Whether this candidate is the one `request` asked evidence for.
    pub(super) fn is_for(&self, request: EvidenceRequest) -> bool {
        self.evidence == request
    }

    /// Restarts evidence for speech that resumed at `sample` while the hold is
    /// still in place, without extending the hold.
    pub(super) fn continue_speech(&mut self, sample: u64, now: Instant) -> Option<EvidenceRequest> {
        if !self.held {
            return None;
        }
        self.evidence.speech_start = sample;
        self.speech_started = now;
        self.speech_end = None;
        self.opening_word = None;
        Some(self.evidence)
    }

    /// Releases the hold; returns the candidate id if the reply was held.
    pub(super) fn release(&mut self) -> Option<u64> {
        std::mem::replace(&mut self.held, false).then_some(self.evidence.candidate_id)
    }

    /// When the hold expires and the reply resumes, or `None` once released.
    pub(in crate::conversation::reply) fn deadline(&self) -> Option<Instant> {
        let duration = if self.has_tentative_speech {
            SPEECH_EVIDENCE_DEADLINE
        } else if self.speech_end.is_none() && self.opening_word.is_some() {
            OPENING_RETRY_DEADLINE
        } else {
            EVIDENCE_DEADLINE
        };
        self.held.then_some(self.hold_started + duration)
    }

    /// How long the reply has been held at `now`.
    pub(in crate::conversation::reply) fn hold_age(&self, now: Instant) -> Duration {
        now.saturating_duration_since(self.hold_started)
    }

    fn observe_tentative_speech(&mut self, now: Instant) -> bool {
        if !self.accepts_tentative_speech(now) {
            return false;
        }
        self.has_tentative_speech = true;
        true
    }

    fn accepts_tentative_speech(&self, now: Instant) -> bool {
        self.speech_end.is_none() && self.deadline().is_some_and(|deadline| now < deadline)
    }

    /// Classifies the words `heard` against the reply's `reference` words,
    /// extending the hold for tentative speech while it is still live.
    pub(super) fn observe_evidence(
        &mut self,
        source: EvidenceSource,
        heard: &[String],
        reference: &[String],
        now: Instant,
    ) -> EarlyEvidence {
        let evidence = classify_early_evidence(heard, reference);
        match evidence {
            EarlyEvidence::Pending => {
                let word = tentative_word(heard, reference);
                if self.observe_early_word(source, word, now) {
                    EarlyEvidence::TentativeSpeech
                } else {
                    EarlyEvidence::Pending
                }
            }
            EarlyEvidence::TentativeSpeech if !self.observe_tentative_speech(now) => {
                EarlyEvidence::Pending
            }
            result => result,
        }
    }

    fn observe_early_word(
        &mut self,
        source: EvidenceSource,
        word: Option<&str>,
        now: Instant,
    ) -> bool {
        let accepts = self.accepts_tentative_speech(now);
        match source {
            EvidenceSource::OpeningWindow => {
                if accepts {
                    self.opening_word = word.map(str::to_owned);
                }
                false
            }
            EvidenceSource::RetryWindow => {
                let opening = self.opening_word.take();
                let agrees = accepts && word.is_some() && opening.as_deref() == word;
                if agrees {
                    self.has_tentative_speech = true;
                }
                agrees
            }
            EvidenceSource::PausedSpeech => false,
        }
    }

    /// Records that the candidate's speech stopped at `sample`.
    pub(in crate::conversation::reply) fn stop_speech(&mut self, sample: u64) {
        self.speech_end = Some(sample);
    }

    /// How long the candidate's speech lasted, or has lasted until `now`.
    pub(in crate::conversation::reply) fn speech_duration_ms(&self, now: Instant) -> u32 {
        self.speech_end.map_or_else(
            || {
                now.saturating_duration_since(self.speech_started)
                    .as_millis()
                    .min(u32::MAX as u128) as u32
            },
            |end| milliseconds(end.saturating_sub(self.evidence.speech_start)),
        )
    }
}

#[cfg(test)]
mod tests;
