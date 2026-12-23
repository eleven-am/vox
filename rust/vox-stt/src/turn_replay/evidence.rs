//! The records a replayed session produces for each pause and overall.

use serde::{Deserialize, Serialize};

/// What a replayed session recorded about one pause.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PauseEvidence {
    /// The sample where the speech before the pause ended.
    pub speech_end_sample: u64,
    /// Earlier pauses in the session the speaker resumed after.
    #[serde(default)]
    pub prior_resumes: u32,
    /// The total length, in samples, of those earlier pauses.
    #[serde(default)]
    pub prior_pause_samples: u64,
    /// Voiced samples in the session before the pause.
    #[serde(default)]
    pub voiced_samples: u64,
    /// The pause's Smart Turn score, once it was computed.
    pub score: Option<PauseScore>,
    /// When the endpoint first read the score.
    pub score_seen: Option<ScoreObservation>,
    /// How the pause ended.
    pub outcome: Option<PauseOutcome>,
}

/// A pause's Smart Turn score and how long it took.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PauseScore {
    /// The probability that the turn is complete.
    pub probability: f32,
    /// Milliseconds from the pause starting to the score being ready.
    pub ready_after_candidate_ms: f64,
}

/// Where the session was when the endpoint read a pause's score.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ScoreObservation {
    /// The session sample reached.
    pub cursor: u64,
    /// Samples of silence confirmed in the pause by then.
    pub confirmed_silence: u64,
}

/// How a pause ended.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PauseOutcome {
    /// Speech resumed in the pause.
    Resumed {
        /// The session sample reached.
        cursor: u64,
        /// Samples of silence confirmed before speech resumed.
        #[serde(default)]
        confirmed_silence: u64,
    },
    /// The endpoint ended the turn at the pause.
    Committed {
        /// The session sample reached.
        cursor: u64,
    },
    /// The audio ended during the pause.
    Eof {
        /// The session sample reached.
        cursor: u64,
        /// Samples of silence confirmed before the audio ended.
        confirmed_silence: u64,
    },
}

/// Everything a replayed session recorded.
#[derive(Default)]
pub struct Observation {
    /// Pauses whose Smart Turn score finished.
    pub predictions: usize,
    /// Scored pauses whose Parakeet decode also ran.
    pub paired_requests: usize,
    /// Paired pauses whose Smart Turn and Parakeet work overlapped in time.
    pub overlaps: usize,
    /// The total overlap, in milliseconds.
    pub overlap_ms: f64,
    /// Every pause, in order.
    pub pauses: Vec<PauseEvidence>,
    /// The sample where speech last started.
    pub last_onset: Option<u64>,
    /// The span, in samples, of the last published segment.
    pub last_segment: Option<(u64, u64)>,
    /// Turn previews sent.
    pub previews: usize,
}
