//! Endpoint replay collection: a conversation session that records, for each
//! pause, its endpoint features, Smart Turn score and outcome, for endpoint
//! calibration and replay. Built only with the `turn-replay` feature.

use std::{
    sync::{Arc, Mutex},
    time::Instant,
};

use serde::{Deserialize, Serialize};

use crate::{live::LiveSession, Error, LiveFormat, Result, SmartTurn, Stt};
type Runs = Arc<Mutex<TraceState>>;

#[derive(Default)]
struct TraceState {
    pauses: Vec<PauseRun>,
    last_onset: Option<u64>,
    last_segment: Option<(u64, u64)>,
    previews: usize,
}

#[derive(Clone, Copy, Default)]
struct WorkSpan {
    started: Option<Instant>,
    finished: Option<Instant>,
}

struct PauseRun {
    detector: WorkSpan,
    parakeet: WorkSpan,
    cancelled: bool,
    started: Instant,
    evidence: PauseEvidence,
}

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

/// The recorder a replayed session writes its pauses into. Clones share it.
#[derive(Clone)]
pub struct Trace(Runs);

impl Trace {
    pub(crate) fn new() -> Self {
        Self(Runs::default())
    }

    pub(crate) fn speech_onset(&self, cursor: u64) {
        self.0.lock().unwrap().last_onset = Some(cursor);
    }

    pub(crate) fn segment(&self, start: u64, end: u64) {
        self.0.lock().unwrap().last_segment = Some((start, end));
    }

    pub(crate) fn preview(&self) {
        self.0.lock().unwrap().previews += 1;
    }

    pub(crate) fn begin_pause(&self, speech_end_sample: u64) -> PauseTrace {
        let mut runs = self.0.lock().unwrap();
        let index = runs.pauses.len();
        runs.pauses.push(PauseRun {
            detector: WorkSpan::default(),
            parakeet: WorkSpan::default(),
            cancelled: false,
            started: Instant::now(),
            evidence: PauseEvidence {
                speech_end_sample,
                prior_resumes: 0,
                prior_pause_samples: 0,
                voiced_samples: 0,
                score: None,
                score_seen: None,
                outcome: None,
            },
        });
        PauseTrace {
            index,
            runs: self.0.clone(),
        }
    }

    /// The session's observation. Fails if a pause's Smart Turn scoring was
    /// neither finished nor cancelled.
    pub fn finish(self) -> Result<Observation> {
        let runs = self.0.lock().unwrap();
        let mut observation = Observation {
            last_onset: runs.last_onset,
            last_segment: runs.last_segment,
            previews: runs.previews,
            ..Observation::default()
        };
        for run in &runs.pauses {
            observation.pauses.push(run.evidence.clone());
            let Some(detector_end) = run.detector.finished else {
                if run.cancelled {
                    continue;
                }
                return Err(Error::Model("Smart Turn scoring did not finish".into()));
            };
            observation.predictions += 1;
            if let (Some(detector_start), Some(stt_start), Some(stt_end)) = (
                run.detector.started,
                run.parakeet.started,
                run.parakeet.finished,
            ) {
                observation.paired_requests += 1;
                let start = detector_start.max(stt_start);
                let end = detector_end.min(stt_end);
                if end > start {
                    observation.overlaps += 1;
                    observation.overlap_ms += end.duration_since(start).as_secs_f64() * 1_000.0;
                }
            }
        }
        Ok(observation)
    }
}

/// Opens a conversation session on `stt` that records its pauses, and the
/// trace to read them from once the session ends.
pub fn open(stt: &Stt, format: LiveFormat, model: SmartTurn) -> Result<(LiveSession, Trace)> {
    let trace = Trace::new();
    let live = stt.open_replay(format, model, trace.clone())?;
    Ok((live, trace))
}

#[derive(Clone)]
pub(crate) struct PauseTrace {
    index: usize,
    runs: Runs,
}

impl PauseTrace {
    pub(crate) fn features(
        &self,
        prior_resumes: u32,
        prior_pause_samples: u64,
        voiced_samples: u64,
    ) {
        let mut runs = self.runs.lock().unwrap();
        let evidence = &mut runs.pauses[self.index].evidence;
        evidence.prior_resumes = prior_resumes;
        evidence.prior_pause_samples = prior_pause_samples;
        evidence.voiced_samples = voiced_samples;
    }

    pub(crate) fn score_ready(&self, probability: f32) {
        let mut runs = self.runs.lock().unwrap();
        let run = &mut runs.pauses[self.index];
        run.evidence.score = Some(PauseScore {
            probability,
            ready_after_candidate_ms: run.started.elapsed().as_secs_f64() * 1_000.0,
        });
    }

    pub(crate) fn score_seen(&self, cursor: u64, confirmed_silence: u64) {
        self.runs.lock().unwrap().pauses[self.index]
            .evidence
            .score_seen = Some(ScoreObservation {
            cursor,
            confirmed_silence,
        });
    }

    pub(crate) fn close(&self, outcome: PauseOutcome) {
        self.runs.lock().unwrap().pauses[self.index]
            .evidence
            .outcome = Some(outcome);
    }

    pub(crate) fn detector_started(&self) {
        self.runs.lock().unwrap().pauses[self.index]
            .detector
            .started = Some(Instant::now());
    }

    pub(crate) fn detector_finished(&self) {
        self.runs.lock().unwrap().pauses[self.index]
            .detector
            .finished = Some(Instant::now());
    }

    pub(crate) fn detector_cancelled(&self) {
        self.runs.lock().unwrap().pauses[self.index].cancelled = true;
    }
    pub(crate) fn parakeet_started(&self) {
        self.runs.lock().unwrap().pauses[self.index]
            .parakeet
            .started = Some(Instant::now());
    }

    pub(crate) fn parakeet_finished(&self) {
        self.runs.lock().unwrap().pauses[self.index]
            .parakeet
            .finished = Some(Instant::now());
    }
}
