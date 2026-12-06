use std::{
    sync::{Arc, Mutex},
    time::Instant,
};

use tokio::task::JoinHandle;

use crate::{live::LiveSession, scheduler::Work, Error, LiveFormat, Result, Stt, SAMPLE_RATE};

const MAX_SILENCE: u64 = SAMPLE_RATE as u64 * 35 / 10;
pub(crate) const AUDIO_LIMIT: u64 = SAMPLE_RATE as u64 * 8;
const COMPLETE_THRESHOLD: f32 = 0.5;

pub type Detector = Arc<dyn Fn(&[f32]) -> Result<f32> + Send + Sync>;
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
}

#[derive(Default)]
pub struct Observation {
    pub predictions: usize,
    pub paired_requests: usize,
    pub overlaps: usize,
    pub overlap_ms: f64,
}

pub struct Trace(Runs);

impl Trace {
    pub fn finish(self) -> Result<Observation> {
        let runs = self.0.lock().unwrap();
        let mut observation = Observation::default();
        for run in runs.iter() {
            let Some(detector_end) = run.detector.finished else {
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

pub fn open(stt: &Stt, format: LiveFormat, detector: Detector) -> Result<(LiveSession, Trace)> {
    let runs = Runs::default();
    let hook = ReplayTurn {
        detector,
        runs: runs.clone(),
        scoring: None,
        retired: None,
    };
    let admission = stt.scheduler.admit(Work::Live)?;
    let live = LiveSession::with_replay(admission, &stt.live, format, hook)?;
    Ok((live, Trace(runs)))
}

#[derive(Clone)]
pub(crate) struct PauseTrace {
    index: usize,
    runs: Runs,
}

impl PauseTrace {
    pub(crate) fn parakeet_started(&self) {
        self.runs.lock().unwrap()[self.index].parakeet.started = Some(Instant::now());
    }

    pub(crate) fn parakeet_finished(&self) {
        self.runs.lock().unwrap()[self.index].parakeet.finished = Some(Instant::now());
    }
}

pub(crate) struct ReplayTurn {
    detector: Detector,
    runs: Runs,
    scoring: Option<Score>,
    retired: Option<JoinHandle<Result<f32>>>,
}

struct Score {
    worker: Option<JoinHandle<Result<f32>>>,
    verdict: Option<bool>,
}

impl ReplayTurn {
    pub(crate) fn score(&mut self, audio: Vec<f32>) -> Result<PauseTrace> {
        self.resume();
        self.collect_retired()?;
        if self.retired.is_some() {
            return Err(Error::Model("overlapping Smart Turn CPU jobs in one session".into()));
        }
        let index = {
            let mut runs = self.runs.lock().unwrap();
            let index = runs.len();
            runs.push(PauseRun::default());
            index
        };
        let trace = PauseTrace {
            index,
            runs: self.runs.clone(),
        };
        let worker_trace = trace.clone();
        let detector = self.detector.clone();
        let worker = tokio::runtime::Handle::current().spawn_blocking(move || {
            worker_trace.runs.lock().unwrap()[index].detector.started = Some(Instant::now());
            let probability = detector(&audio)?;
            if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
                return Err(Error::Model("invalid Smart Turn probability".into()));
            }
            worker_trace.runs.lock().unwrap()[index].detector.finished = Some(Instant::now());
            Ok(probability)
        });
        self.scoring = Some(Score {
            worker: Some(worker),
            verdict: None,
        });
        Ok(trace)
    }

    pub(crate) fn resume(&mut self) {
        if let Some(worker) = self.scoring.take().and_then(|score| score.worker) {
            self.retired = Some(worker);
        }
    }

    pub(crate) fn allows_finish(&mut self, silence: u64) -> Result<bool> {
        self.collect_retired()?;
        let score = self
            .scoring
            .as_mut()
            .ok_or_else(|| Error::Model("missing Smart Turn score for pause".into()))?;
        if score.worker.as_ref().is_some_and(JoinHandle::is_finished) {
            score.verdict = Some(read_score(score.worker.take().unwrap())? > COMPLETE_THRESHOLD);
        }
        release(score.verdict, silence)
    }

    pub(crate) fn check_end_of_input(&mut self) -> Result<()> {
        self.resume();
        self.collect_retired()?;
        if self.retired.is_some() {
            return Err(Error::Model("EOF reached while Smart Turn was running".into()));
        }
        Ok(())
    }

    fn collect_retired(&mut self) -> Result<()> {
        if self.retired.as_ref().is_some_and(JoinHandle::is_finished) {
            read_score(self.retired.take().unwrap())?;
        }
        Ok(())
    }
}

fn release(verdict: Option<bool>, silence: u64) -> Result<bool> {
    match (verdict, silence >= MAX_SILENCE) {
        (Some(done), at_ceiling) => Ok(done || at_ceiling),
        (None, false) => Ok(false),
        (None, true) => Err(Error::Model("Smart Turn exceeded the replay deadline".into())),
    }
}

fn read_score(worker: JoinHandle<Result<f32>>) -> Result<f32> {
    tokio::runtime::Handle::current()
        .block_on(worker)
        .map_err(|error| Error::Model(format!("Smart Turn task failed: {error}")))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incomplete_holds_through_three_seconds_without_a_silent_fallback() {
        assert!(release(Some(true), SAMPLE_RATE as u64).unwrap());
        assert!(!release(Some(false), SAMPLE_RATE as u64 * 3).unwrap());
        assert!(release(Some(false), MAX_SILENCE).unwrap());
        assert!(release(None, MAX_SILENCE).is_err());
    }
}
