use std::{
    sync::{Arc, Mutex},
    time::Instant,
};

use serde::{Deserialize, Serialize};

use crate::{live::LiveSession, scheduler::Work, Error, LiveFormat, Result, SmartTurn, Stt};
type Runs = Arc<Mutex<Vec<PauseRun>>>;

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

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PauseEvidence {
    pub speech_end_sample: u64,
    pub score: Option<PauseScore>,
    pub score_seen: Option<ScoreObservation>,
    pub outcome: Option<PauseOutcome>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PauseScore {
    pub probability: f32,
    pub ready_after_candidate_ms: f64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ScoreObservation {
    pub cursor: u64,
    pub confirmed_silence: u64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PauseOutcome {
    Resumed { cursor: u64 },
    Committed { cursor: u64 },
}

#[derive(Default)]
pub struct Observation {
    pub predictions: usize,
    pub paired_requests: usize,
    pub overlaps: usize,
    pub overlap_ms: f64,
    pub pauses: Vec<PauseEvidence>,
}

#[derive(Clone)]
pub struct Trace(Runs);

impl Trace {
    pub(crate) fn begin_pause(&self, speech_end_sample: u64) -> PauseTrace {
        let mut runs = self.0.lock().unwrap();
        let index = runs.len();
        runs.push(PauseRun {
            detector: WorkSpan::default(),
            parakeet: WorkSpan::default(),
            cancelled: false,
            started: Instant::now(),
            evidence: PauseEvidence {
                speech_end_sample,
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

    pub fn finish(self) -> Result<Observation> {
        let runs = self.0.lock().unwrap();
        let mut observation = Observation::default();
        for run in runs.iter() {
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

pub fn open(stt: &Stt, format: LiveFormat, model: SmartTurn) -> Result<(LiveSession, Trace)> {
    let runs = Runs::default();
    let admission = stt.scheduler.admit(Work::Live)?;
    let trace = Trace(runs);
    let live = LiveSession::with_replay(admission, &stt.live, format, model, trace.clone())?;
    Ok((live, trace))
}

#[derive(Clone)]
pub(crate) struct PauseTrace {
    index: usize,
    runs: Runs,
}

impl PauseTrace {
    pub(crate) fn score_ready(&self, probability: f32) {
        let mut runs = self.runs.lock().unwrap();
        let run = &mut runs[self.index];
        run.evidence.score = Some(PauseScore {
            probability,
            ready_after_candidate_ms: run.started.elapsed().as_secs_f64() * 1_000.0,
        });
    }

    pub(crate) fn score_seen(&self, cursor: u64, confirmed_silence: u64) {
        self.runs.lock().unwrap()[self.index].evidence.score_seen = Some(ScoreObservation {
            cursor,
            confirmed_silence,
        });
    }

    pub(crate) fn close(&self, outcome: PauseOutcome) {
        self.runs.lock().unwrap()[self.index].evidence.outcome = Some(outcome);
    }

    pub(crate) fn detector_started(&self) {
        self.runs.lock().unwrap()[self.index].detector.started = Some(Instant::now());
    }

    pub(crate) fn detector_finished(&self) {
        self.runs.lock().unwrap()[self.index].detector.finished = Some(Instant::now());
    }

    pub(crate) fn detector_cancelled(&self) {
        self.runs.lock().unwrap()[self.index].cancelled = true;
    }
    pub(crate) fn parakeet_started(&self) {
        self.runs.lock().unwrap()[self.index].parakeet.started = Some(Instant::now());
    }

    pub(crate) fn parakeet_finished(&self) {
        self.runs.lock().unwrap()[self.index].parakeet.finished = Some(Instant::now());
    }
}
