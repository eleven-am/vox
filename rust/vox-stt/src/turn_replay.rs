use std::{
    sync::{Arc, Mutex},
    time::Instant,
};

use crate::{live::LiveSession, scheduler::Work, Error, LiveFormat, Result, SmartTurn, Stt};
type Runs = Arc<Mutex<Vec<PauseRun>>>;

#[derive(Clone, Copy, Default)]
struct WorkSpan {
    started: Option<Instant>,
    finished: Option<Instant>,
}

#[derive(Default)]
struct PauseRun {
    detector: WorkSpan,
    parakeet: WorkSpan,
    cancelled: bool,
}

#[derive(Default)]
pub struct Observation {
    pub predictions: usize,
    pub paired_requests: usize,
    pub overlaps: usize,
    pub overlap_ms: f64,
}

#[derive(Clone)]
pub struct Trace(Runs);

impl Trace {
    pub(crate) fn begin_pause(&self) -> PauseTrace {
        let mut runs = self.0.lock().unwrap();
        let index = runs.len();
        runs.push(PauseRun::default());
        PauseTrace {
            index,
            runs: self.0.clone(),
        }
    }

    pub fn finish(self) -> Result<Observation> {
        let runs = self.0.lock().unwrap();
        let mut observation = Observation::default();
        for run in runs.iter() {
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
