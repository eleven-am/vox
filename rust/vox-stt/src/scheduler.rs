use std::{
    collections::VecDeque,
    sync::{Arc, Condvar, Mutex},
    thread,
};

use tokio::sync::{oneshot, watch, OwnedSemaphorePermit, Semaphore, TryAcquireError};

use crate::{parakeet::Recognition, Error, Limits, Result, MAX_WINDOW_SAMPLES};

const MAX_LIVE_BURST: usize = 3;

#[derive(Clone, Copy)]
pub(crate) enum Work {
    Live,
    Recording,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Load {
    pub live_sessions: usize,
    pub recordings: usize,
    pub pending_windows: usize,
    pub pending_samples: usize,
    pub decoding_samples: usize,
    pub available: bool,
}

pub(crate) struct Scheduler {
    queue: Arc<Queue>,
    live: Arc<Semaphore>,
    recordings: Arc<Semaphore>,
    limits: Limits,
}

impl Scheduler {
    pub fn start<D>(
        limits: Limits,
        initialize: impl FnOnce() -> Result<D> + Send + 'static,
    ) -> Result<Arc<Self>>
    where
        D: FnMut(&[f32]) -> Result<Recognition> + 'static,
    {
        let queue = Arc::new(Queue::default());
        let worker_queue = Arc::clone(&queue);
        let (ready, readiness) = std::sync::mpsc::sync_channel(0);
        thread::Builder::new()
            .name("vox-stt-cuda".into())
            .spawn(move || {
                let decode = match initialize() {
                    Ok(decode) => decode,
                    Err(error) => {
                        let _ = ready.send(Err(error));
                        return;
                    }
                };
                if ready.send(Ok(())).is_ok() {
                    run_worker(worker_queue, decode);
                }
            })
            .map_err(Error::Resource)?;
        readiness.recv().map_err(|_| Error::Closed)??;
        Ok(Arc::new(Self {
            queue,
            limits,
            live: Arc::new(Semaphore::new(limits.live_sessions)),
            recordings: Arc::new(Semaphore::new(limits.recordings)),
        }))
    }

    pub fn load(&self) -> Load {
        let state = self.queue.state.lock().unwrap();
        let pending_samples = state
            .live
            .iter()
            .chain(&state.recordings)
            .map(|job| job.audio.len())
            .sum();
        Load {
            live_sessions: self.limits.live_sessions - self.live.available_permits(),
            recordings: self.limits.recordings - self.recordings.available_permits(),
            pending_windows: state.live.len() + state.recordings.len(),
            pending_samples,
            decoding_samples: state.decoding_samples,
            available: !state.closed,
        }
    }

    pub fn admit(self: &Arc<Self>, work: Work) -> Result<Admission> {
        if self.queue.state.lock().unwrap().closed {
            return Err(Error::Closed);
        }
        let semaphore = match work {
            Work::Live => &self.live,
            Work::Recording => &self.recordings,
        };
        let slot = Arc::clone(semaphore)
            .try_acquire_owned()
            .map_err(|error| match error {
                TryAcquireError::NoPermits => Error::Busy,
                TryAcquireError::Closed => Error::Closed,
            })?;
        Ok(Admission {
            scheduler: Arc::clone(self),
            slot: Arc::new(slot),
            work,
        })
    }

    pub fn close(&self) {
        self.queue.close();
    }
}

impl Drop for Scheduler {
    fn drop(&mut self) {
        self.queue.close();
    }
}

pub(crate) struct Admission {
    scheduler: Arc<Scheduler>,
    slot: Arc<OwnedSemaphorePermit>,
    work: Work,
}

impl Admission {
    pub fn closed(&self) -> watch::Receiver<bool> {
        self.scheduler.queue.closed.subscribe()
    }

    pub fn hold_slot(&self) -> Arc<OwnedSemaphorePermit> {
        Arc::clone(&self.slot)
    }

    pub async fn decode(&mut self, audio: Vec<f32>) -> Result<Recognition> {
        if audio.is_empty() || audio.len() > MAX_WINDOW_SAMPLES {
            return Err(Error::InvalidAudio("invalid inference window length"));
        }
        let queue = &self.scheduler.queue;
        let (reply, result) = oneshot::channel();
        queue.push(
            self.work,
            Decode {
                slot: Arc::clone(&self.slot),
                audio,
                reply,
            },
        )?;
        let _pending = Pending {
            queue,
            slot: &self.slot,
            work: self.work,
        };
        result.await.map_err(|_| Error::Closed)?
    }
}

struct Decode {
    slot: Arc<OwnedSemaphorePermit>,
    audio: Vec<f32>,
    reply: oneshot::Sender<Result<Recognition>>,
}

struct Pending<'a> {
    queue: &'a Queue,
    slot: &'a Arc<OwnedSemaphorePermit>,
    work: Work,
}

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        self.queue
            .state
            .lock()
            .unwrap()
            .jobs(self.work)
            .retain(|job| !Arc::ptr_eq(self.slot, &job.slot));
    }
}

struct Queue {
    state: Mutex<QueueState>,
    ready: Condvar,
    closed: watch::Sender<bool>,
}

impl Default for Queue {
    fn default() -> Self {
        Self {
            state: Mutex::default(),
            ready: Condvar::new(),
            closed: watch::channel(false).0,
        }
    }
}

impl Queue {
    fn push(&self, work: Work, job: Decode) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        if state.closed {
            return Err(Error::Closed);
        }
        state.jobs(work).push_back(job);
        self.ready.notify_one();
        Ok(())
    }

    fn next(&self) -> Option<Decode> {
        let mut state = self.state.lock().unwrap();
        loop {
            if state.closed {
                return None;
            }
            if let Some(job) = state.pop() {
                state.decoding_samples = job.audio.len();
                return Some(job);
            }
            state = self.ready.wait(state).unwrap();
        }
    }

    fn close(&self) {
        let mut state = self.state.lock().unwrap();
        state.close();
        self.closed.send_replace(true);
        self.ready.notify_all();
    }
}

#[derive(Default)]
struct QueueState {
    live: VecDeque<Decode>,
    recordings: VecDeque<Decode>,
    consecutive_live: usize,
    decoding_samples: usize,
    closed: bool,
}

impl QueueState {
    fn jobs(&mut self, work: Work) -> &mut VecDeque<Decode> {
        match work {
            Work::Live => &mut self.live,
            Work::Recording => &mut self.recordings,
        }
    }

    fn pop(&mut self) -> Option<Decode> {
        if !self.live.is_empty()
            && (self.recordings.is_empty() || self.consecutive_live < MAX_LIVE_BURST)
        {
            self.consecutive_live = (self.consecutive_live + 1).min(MAX_LIVE_BURST);
            self.live.pop_front()
        } else {
            self.consecutive_live = 0;
            self.recordings.pop_front()
        }
    }

    fn close(&mut self) {
        self.closed = true;
        self.live.clear();
        self.recordings.clear();
    }
}

struct Worker(Arc<Queue>);

impl Drop for Worker {
    fn drop(&mut self) {
        self.0.state.lock().unwrap().decoding_samples = 0;
        self.0.close();
    }
}

fn run_worker(queue: Arc<Queue>, mut decode: impl FnMut(&[f32]) -> Result<Recognition>) {
    let worker = Worker(queue);
    while let Some(Decode { slot, audio, reply }) = worker.0.next() {
        let result = (!reply.is_closed()).then(|| decode(&audio));
        drop(audio);
        drop(slot);
        worker.0.state.lock().unwrap().decoding_samples = 0;
        if let Some(result) = result {
            let fatal = result.is_err();
            let _ = reply.send(result);
            if fatal {
                worker.0.close();
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::mpsc, time::Duration};

    use tokio::{sync::oneshot, task, time::timeout};

    use super::*;

    fn recognized(audio: &[f32]) -> Result<Recognition> {
        Ok(Recognition {
            text: audio[0].to_string(),
            tokens: Vec::new(),
            offsets: Vec::new(),
        })
    }

    async fn wait_until(mut predicate: impl FnMut() -> bool) {
        timeout(Duration::from_secs(3), async {
            while !predicate() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn live_finals_run_before_waiting_recordings_without_starving_them() {
        let limits = Limits {
            recordings: 2,
            live_sessions: 4,
            ..Limits::default()
        };
        let (blocked, started) = oneshot::channel();
        let (release, resume) = mpsc::channel();
        let (report, mut reports) = tokio::sync::mpsc::unbounded_channel();
        let scheduler = Scheduler::start(limits, move || {
            let mut first = Some(blocked);
            Ok(move |audio: &[f32]| {
                if let Some(first) = first.take() {
                    first.send(()).unwrap();
                    resume.recv_timeout(Duration::from_secs(3)).unwrap();
                }
                report.send(audio[0] as u32).unwrap();
                recognized(audio)
            })
        })
        .unwrap();
        let mut jobs = Vec::new();
        let mut first = scheduler.admit(Work::Recording).unwrap();
        jobs.push(task::spawn(async move { first.decode(vec![0.0]).await }));
        timeout(Duration::from_secs(3), started)
            .await
            .unwrap()
            .unwrap();
        for (index, work) in [
            Work::Recording,
            Work::Live,
            Work::Live,
            Work::Live,
            Work::Live,
        ]
        .into_iter()
        .enumerate()
        {
            let mut admission = scheduler.admit(work).unwrap();
            jobs.push(task::spawn(async move {
                admission.decode(vec![(index + 1) as f32]).await
            }));
            wait_until(|| scheduler.load().pending_windows == index + 1).await;
        }
        assert!(matches!(scheduler.admit(Work::Live), Err(Error::Busy)));
        release.send(()).unwrap();
        for expected in [0, 2, 3, 4, 1, 5] {
            assert_eq!(
                timeout(Duration::from_secs(3), reports.recv())
                    .await
                    .unwrap(),
                Some(expected)
            );
        }
        for job in jobs {
            job.await.unwrap().unwrap();
        }
        assert_eq!(scheduler.load().pending_samples, 0);
    }

    #[tokio::test]
    async fn cancelling_queued_work_frees_it_but_running_work_keeps_its_slot() {
        let limits = Limits {
            recordings: 1,
            live_sessions: 1,
            ..Limits::default()
        };
        let (blocked, started) = oneshot::channel();
        let (release, resume) = mpsc::channel();
        let scheduler = Scheduler::start(limits, move || {
            let mut first = Some(blocked);
            Ok(move |audio: &[f32]| {
                first.take().unwrap().send(()).unwrap();
                resume.recv_timeout(Duration::from_secs(3)).unwrap();
                recognized(audio)
            })
        })
        .unwrap();
        let mut recording = scheduler.admit(Work::Recording).unwrap();
        let active = task::spawn(async move { recording.decode(vec![0.0; 5]).await });
        timeout(Duration::from_secs(3), started)
            .await
            .unwrap()
            .unwrap();
        let mut live = scheduler.admit(Work::Live).unwrap();
        let queued = task::spawn(async move { live.decode(vec![0.0; 3]).await });
        wait_until(|| scheduler.load().pending_samples == 3).await;

        queued.abort();
        active.abort();
        assert!(queued.await.unwrap_err().is_cancelled());
        assert!(active.await.unwrap_err().is_cancelled());
        assert_eq!(scheduler.load().pending_samples, 0);
        assert_eq!(scheduler.load().decoding_samples, 5);
        assert!(scheduler.admit(Work::Live).is_ok());
        assert!(matches!(scheduler.admit(Work::Recording), Err(Error::Busy)));
        release.send(()).unwrap();
        wait_until(|| scheduler.load().recordings == 0).await;
    }
}
