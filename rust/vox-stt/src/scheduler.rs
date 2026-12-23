use std::{future::Future, pin::Pin, sync::Arc, time::Duration};

use tokio::sync::{watch, OwnedSemaphorePermit, Semaphore, TryAcquireError};
use vox_runtime::{Class, Engine, Gpu, Outcome};

use crate::{
    parakeet::{DecoderReadiness, Recognition},
    Error, Limits, Result, MAX_WINDOW_SAMPLES,
};

#[cfg(feature = "turn-replay")]
use crate::turn_replay::PauseTrace;

const DECODER_RECOVERY_WAIT: Duration = Duration::from_secs(8);

#[derive(Clone, Copy)]
pub(crate) enum Work {
    Live,
    Recording,
    SpokenPrefix,
}

impl Work {
    fn class(self) -> Class {
        match self {
            Self::Live => Class::LiveFinal,
            Self::Recording | Self::SpokenPrefix => Class::Background,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Load {
    pub live_sessions: usize,
    pub recordings: usize,
    pub spoken_prefixes: usize,
    pub pending_windows: usize,
    pub pending_samples: usize,
    pub decoding_samples: usize,
    pub available: bool,
}

type Decode = dyn Fn(Arc<Vec<f32>>) -> Pin<Box<dyn Future<Output = Result<Recognition>> + Send>>
    + Send
    + Sync;

pub(crate) struct Scheduler {
    gpu: Gpu,
    closed: watch::Sender<bool>,
    decode: std::sync::Mutex<Option<Arc<Decode>>>,
    live: Arc<Semaphore>,
    recordings: Arc<Semaphore>,
    spoken_prefix: Arc<Semaphore>,
    limits: Limits,
    readiness: Option<DecoderReadiness>,
}

impl Scheduler {
    #[cfg(test)]
    pub fn start_on<F, D>(gpu: Gpu, limits: Limits, decode: D) -> Arc<Self>
    where
        F: Future<Output = Result<Recognition>> + Send + 'static,
        D: Fn(Arc<Vec<f32>>) -> F + Send + Sync + 'static,
    {
        Self::start_with_readiness(gpu, limits, None, decode)
    }

    pub fn start_with_readiness<F, D>(
        gpu: Gpu,
        limits: Limits,
        readiness: Option<DecoderReadiness>,
        decode: D,
    ) -> Arc<Self>
    where
        F: Future<Output = Result<Recognition>> + Send + 'static,
        D: Fn(Arc<Vec<f32>>) -> F + Send + Sync + 'static,
    {
        let decode: Arc<Decode> = Arc::new(move |audio| Box::pin(decode(audio)));
        Arc::new(Self {
            gpu,
            closed: watch::channel(false).0,
            decode: std::sync::Mutex::new(Some(decode)),
            live: Arc::new(Semaphore::new(limits.live_sessions)),
            recordings: Arc::new(Semaphore::new(limits.recordings)),
            spoken_prefix: Arc::new(Semaphore::new(1)),
            limits,
            readiness,
        })
    }

    pub fn load(&self) -> Load {
        let load = self.gpu.load(Engine::Recognition);
        Load {
            live_sessions: self.limits.live_sessions - self.live.available_permits(),
            recordings: self.limits.recordings - self.recordings.available_permits(),
            spoken_prefixes: 1 - self.spoken_prefix.available_permits(),
            pending_windows: load.pending_jobs,
            pending_samples: load.pending_units,
            decoding_samples: load.running_units,
            available: load.available && !*self.closed.borrow(),
        }
    }

    pub fn admit(self: &Arc<Self>, work: Work) -> Result<Admission> {
        if *self.closed.borrow() {
            return Err(Error::Closed);
        }
        let semaphore = match work {
            Work::Live => &self.live,
            Work::Recording => &self.recordings,
            Work::SpokenPrefix => &self.spoken_prefix,
        };
        if matches!(work, Work::SpokenPrefix) && !self.decoder_idle() {
            return Err(Error::Busy);
        }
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
        self.closed.send_replace(true);
        self.decode.lock().unwrap().take();
    }

    fn decoder_idle(&self) -> bool {
        [Engine::Recognition, Engine::Synthesis]
            .into_iter()
            .all(|engine| {
                let load = self.gpu.load(engine);
                load.available && load.running_units == 0
            })
            && !self.decoder_work_waiting()
    }

    fn decoder_work_waiting(&self) -> bool {
        [Engine::Recognition, Engine::Synthesis]
            .into_iter()
            .any(|engine| self.gpu.load(engine).pending_jobs > 0)
    }

    #[cfg(test)]
    pub fn start<D>(limits: Limits, initialize: impl FnOnce() -> Result<D>) -> Result<Arc<Self>>
    where
        D: FnMut(&[f32]) -> Result<Recognition> + Send + 'static,
    {
        let gpu = Gpu::start().map_err(Error::Resource)?;
        let decode = Arc::new(std::sync::Mutex::new(initialize()?));
        Ok(Self::start_on(gpu, limits, move |audio| {
            let decode = Arc::clone(&decode);
            async move { (decode.lock().unwrap())(&audio) }
        }))
    }
}

#[derive(Clone)]
pub(crate) struct Admission {
    scheduler: Arc<Scheduler>,
    slot: Arc<OwnedSemaphorePermit>,
    work: Work,
}

impl Admission {
    pub async fn decode_live_final(
        &mut self,
        audio: Vec<f32>,
        #[cfg(feature = "turn-replay")] trace: Option<PauseTrace>,
    ) -> Result<Recognition> {
        self.decode_with_recovery(
            audio,
            Class::LiveFinal,
            #[cfg(feature = "turn-replay")]
            trace,
        )
        .await
    }

    async fn decode_with_recovery(
        &mut self,
        audio: Vec<f32>,
        class: Class,
        #[cfg(feature = "turn-replay")] trace: Option<PauseTrace>,
    ) -> Result<Recognition> {
        let audio = Arc::new(audio);
        let result = self
            .decode_inner(
                Arc::clone(&audio),
                class,
                #[cfg(feature = "turn-replay")]
                trace.clone(),
            )
            .await;
        if !matches!(&result, Err(Error::WorkerInterrupted(_))) {
            return result;
        }
        let Some(readiness) = self.scheduler.readiness.clone() else {
            return result;
        };
        match tokio::time::timeout(DECODER_RECOVERY_WAIT, readiness.wait_until_ready()).await {
            Ok(Ok(())) => {
                self.decode_inner(
                    audio,
                    class,
                    #[cfg(feature = "turn-replay")]
                    trace,
                )
                .await
            }
            _ => result,
        }
    }

    pub fn closed(&self) -> watch::Receiver<bool> {
        self.scheduler.closed.subscribe()
    }

    pub fn hold_slot(&self) -> Arc<OwnedSemaphorePermit> {
        Arc::clone(&self.slot)
    }

    pub async fn decode(&mut self, audio: Vec<f32>) -> Result<Recognition> {
        self.decode_inner(
            Arc::new(audio),
            self.work.class(),
            #[cfg(feature = "turn-replay")]
            None,
        )
        .await
    }

    pub(crate) async fn decode_recording(&mut self, audio: Vec<f32>) -> Result<Recognition> {
        self.decode_with_recovery(
            audio,
            Class::Background,
            #[cfg(feature = "turn-replay")]
            None,
        )
        .await
    }

    pub(crate) async fn decode_evidence(&mut self, audio: Vec<f32>) -> Result<Recognition> {
        self.decode_inner(
            Arc::new(audio),
            Class::Background,
            #[cfg(feature = "turn-replay")]
            None,
        )
        .await
    }

    async fn decode_inner(
        &mut self,
        audio: Arc<Vec<f32>>,
        class: Class,
        #[cfg(feature = "turn-replay")] trace: Option<PauseTrace>,
    ) -> Result<Recognition> {
        if audio.is_empty() || audio.len() > MAX_WINDOW_SAMPLES {
            return Err(Error::InvalidAudio("invalid inference window length"));
        }
        let units = audio.len();
        let optional = matches!(self.work, Work::SpokenPrefix);
        let slot = Arc::clone(&self.slot);
        let scheduler = Arc::downgrade(&self.scheduler);
        self.scheduler
            .gpu
            .run_with_outcome(Engine::Recognition, class, units, async move {
                let _slot = slot;
                let Some(scheduler) = scheduler.upgrade() else {
                    return Outcome::success(Err(Error::Closed));
                };
                if optional && scheduler.decoder_work_waiting() {
                    return Outcome::success(Err(Error::Busy));
                }
                let decode = scheduler.decode.lock().unwrap().clone();
                let Some(decode) = decode else {
                    return Outcome::success(Err(Error::Closed));
                };
                #[cfg(feature = "turn-replay")]
                if let Some(trace) = &trace {
                    trace.parakeet_started();
                }
                let result = decode(audio).await;
                #[cfg(feature = "turn-replay")]
                if let Some(trace) = &trace {
                    trace.parakeet_finished();
                }
                if matches!(&result, Err(Error::Model(_) | Error::Closed)) {
                    Outcome::then(result, move || scheduler.close())
                } else {
                    Outcome::success(result)
                }
            })
            .await?
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::mpsc, time::Duration};
    use tokio::{
        sync::oneshot,
        task,
        time::{sleep, timeout},
    };

    use super::*;

    fn recognized(audio: &[f32]) -> Result<Recognition> {
        Ok(Recognition {
            text: audio[0].to_string(),
            tokens: Vec::new(),
            offsets: Vec::new(),
            durations: Vec::new(),
        })
    }

    async fn wait_until(mut predicate: impl FnMut() -> bool) {
        timeout(Duration::from_secs(3), async {
            while !predicate() {
                sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn spoken_prefix_skips_a_busy_gpu_and_has_only_one_admission() {
        let gpu = Gpu::start().unwrap();
        let scheduler = Scheduler::start_on(gpu.clone(), Limits::default(), |audio| async move {
            recognized(&audio)
        });
        let mut prefix = scheduler.admit(Work::SpokenPrefix).unwrap();
        assert!(matches!(
            scheduler.admit(Work::SpokenPrefix),
            Err(Error::Busy)
        ));
        assert_eq!(prefix.decode(vec![0.25]).await.unwrap().text, "0.25");
        drop(prefix);
        let (ready, running) = oneshot::channel();
        let (release, wait) = oneshot::channel();
        let reply = task::spawn(async move {
            gpu.run(Engine::Synthesis, Class::ReplyOpening, 1, async {
                ready.send(()).unwrap();
                wait.await.unwrap();
            })
            .await
            .unwrap();
        });
        running.await.unwrap();
        assert!(matches!(
            scheduler.admit(Work::SpokenPrefix),
            Err(Error::Busy)
        ));
        release.send(()).unwrap();
        reply.await.unwrap();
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
