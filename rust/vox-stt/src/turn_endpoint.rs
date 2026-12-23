//! Smart Turn endpointing: whether a pause in speech ends the turn.
//!
//! [`TurnEndpoint`] scores each pause's audio with Smart Turn and combines
//! that score with the session's [`PauseHistory`] into a resume risk. A risk
//! at or below the calibrated maximum releases the turn; a higher one holds
//! it.

use crate::{
    endpoint_calibration::{risk, MAX_RESUME_RISK},
    Error, Result, SmartTurn, SAMPLE_RATE,
};

#[cfg(feature = "turn-replay")]
use crate::turn_replay::{PauseOutcome, PauseTrace};

mod pause_score;

use pause_score::PauseScore;

const MAX_SCORE_TAIL: u64 = SAMPLE_RATE as u64 / 5;
/// The reported endpoint probability at which a turn is complete.
pub const ENDPOINT_COMPLETION_THRESHOLD: f32 = 1.0 - MAX_RESUME_RISK;

/// A pause's endpoint decision: release the turn, or hold it open.
#[derive(Clone, Copy)]
pub(crate) struct EndpointVerdict {
    /// The probability that the turn is complete: one minus the resume risk.
    pub probability: f32,
    /// Whether the turn ends now.
    pub release: bool,
}

/// What the session has seen so far that bears on whether a pause ends the
/// turn: earlier pauses the speaker resumed after, and the voiced audio.
#[derive(Default)]
pub(crate) struct PauseHistory {
    resumed_pauses: u32,
    resumed_pause_samples: u64,
    voiced_samples: u64,
    last_voiced_end: u64,
}

impl PauseHistory {
    pub(crate) fn observe_voice(&mut self, start: u64, end: u64) {
        self.voiced_samples += end.saturating_sub(start.max(self.last_voiced_end));
        self.last_voiced_end = self.last_voiced_end.max(end);
    }

    pub(crate) fn observe_resumption(&mut self, pause_samples: u64) {
        self.resumed_pauses = self.resumed_pauses.saturating_add(1);
        self.resumed_pause_samples = self.resumed_pause_samples.saturating_add(pause_samples);
    }

    fn resume_risk(&self, smart_turn: f32, pause_samples: u64) -> f32 {
        risk(
            smart_turn,
            pause_samples,
            self.resumed_pauses,
            self.resumed_pause_samples,
            self.voiced_samples,
        )
    }

    #[cfg(feature = "turn-replay")]
    pub(crate) fn trace(&self, trace: &PauseTrace) {
        trace.features(
            self.resumed_pauses,
            self.resumed_pause_samples,
            self.voiced_samples,
        );
    }
}

/// The audio to score for a pause: from speech start, ending at most 200 ms
/// after speech end and no later than `cursor`, and no longer than Smart Turn
/// accepts.
pub(crate) fn score_audio_span(
    speech_start: u64,
    speech_end: u64,
    cursor: u64,
) -> std::ops::Range<u64> {
    let end = cursor.min(speech_end.saturating_add(MAX_SCORE_TAIL));
    let start = speech_start.max(end.saturating_sub(crate::smart_turn::AUDIO_LIMIT as u64));
    start..end
}

/// Scores pauses and turns their scores into verdicts.
pub(crate) struct TurnEndpoint {
    model: SmartTurn,
    score: Option<PauseScore>,
    scoring: Scoring,
}

enum Scoring {
    Background,
    #[cfg(feature = "turn-replay")]
    SynchronousReplay,
}

impl TurnEndpoint {
    pub(crate) fn new(model: SmartTurn) -> Self {
        Self {
            model,
            score: None,
            scoring: Scoring::Background,
        }
    }

    #[cfg(feature = "turn-replay")]
    pub(crate) fn for_collection(model: SmartTurn) -> Self {
        Self {
            scoring: Scoring::SynchronousReplay,
            ..Self::new(model)
        }
    }

    /// Starts scoring a new pause's `audio`, replacing any earlier pause.
    pub(crate) fn start(
        &mut self,
        audio: Vec<f32>,
        #[cfg(feature = "turn-replay")] trace: Option<PauseTrace>,
        #[cfg(feature = "turn-replay")] request_cursor: u64,
        #[cfg(feature = "turn-replay")] request_pause_samples: u64,
    ) -> Result<()> {
        self.score = Some(match self.scoring {
            Scoring::Background => PauseScore::in_background(
                &self.model,
                audio,
                #[cfg(feature = "turn-replay")]
                trace,
            ),
            #[cfg(feature = "turn-replay")]
            Scoring::SynchronousReplay => PauseScore::synchronously(
                &self.model,
                &audio,
                trace,
                request_cursor,
                request_pause_samples,
            )?,
        });
        Ok(())
    }

    /// Forgets the current pause because speech resumed.
    pub(crate) fn resume(&mut self) {
        self.score = None;
    }

    #[cfg(feature = "turn-replay")]
    pub(crate) fn observe_resumption(&self, cursor: u64, confirmed_silence: u64) {
        if let Some(trace) = self.score.as_ref().and_then(|score| score.trace.as_ref()) {
            trace.close(PauseOutcome::Resumed {
                cursor,
                confirmed_silence,
            });
        }
    }

    #[cfg(feature = "turn-replay")]
    pub(crate) fn observe_eof(&self, cursor: u64, confirmed_silence: u64) {
        if let Some(trace) = self.score.as_ref().and_then(|score| score.trace.as_ref()) {
            trace.close(PauseOutcome::Eof {
                cursor,
                confirmed_silence,
            });
        }
    }

    #[cfg(feature = "turn-replay")]
    pub(crate) fn observe_commit(&self, cursor: u64) {
        if let Some(trace) = self.score.as_ref().and_then(|score| score.trace.as_ref()) {
            trace.close(PauseOutcome::Committed { cursor });
        }
    }

    /// The current pause's verdict, or `None` while its score is pending or
    /// there is nothing new to report. Fails if no pause was started or
    /// scoring failed.
    pub(crate) fn poll(
        &mut self,
        history: &PauseHistory,
        pause_samples: u64,
        can_release: bool,
        #[cfg(feature = "turn-replay")] cursor: u64,
    ) -> Result<Option<EndpointVerdict>> {
        let Some(score) = &mut self.score else {
            return Err(Error::Model("missing Smart Turn score for pause".into()));
        };
        let Some(acoustic_score) = score.acoustic_score(
            #[cfg(feature = "turn-replay")]
            cursor,
            #[cfg(feature = "turn-replay")]
            pause_samples,
        )?
        else {
            return Ok(None);
        };
        Ok(score.decide(
            history.resume_risk(acoustic_score, pause_samples),
            can_release,
        ))
    }
}

#[cfg(test)]
#[path = "turn_endpoint_tests.rs"]
mod tests;
