//! Admission and GPU scheduling for every Parakeet decode.
//!
//! The scheduler bounds live sessions, recordings and spoken-prefix requests
//! with their own slots, and queues each decode on the shared GPU at its
//! work's priority. An [`Admission`] is one admitted request's handle for
//! decoding (`admission`).

mod admission;

use std::{future::Future, pin::Pin, sync::Arc};

use tokio::sync::{watch, Semaphore, TryAcquireError};
use vox_runtime::{cuda::recovery::Attempt, Class, Engine, Gpu};

use crate::{
    parakeet::{DecoderReadiness, Recognition},
    Error, Limits, Result,
};

pub(crate) use self::admission::Admission;

/// The kind of request a slot is admitted for.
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

/// Recognition capacity and GPU queue state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Load {
    /// Live sessions admitted.
    pub live_sessions: usize,
    /// Recordings admitted.
    pub recordings: usize,
    /// Spoken-prefix requests admitted, at most one.
    pub spoken_prefixes: usize,
    /// Decode windows waiting on the GPU queue.
    pub pending_windows: usize,
    /// Samples in the waiting windows.
    pub pending_samples: usize,
    /// Samples being decoded now.
    pub decoding_samples: usize,
    /// Whether the GPU is available and the scheduler open.
    pub available: bool,
}

type Decode = dyn Fn(Arc<Vec<f32>>, Attempt) -> Pin<Box<dyn Future<Output = Result<Recognition>> + Send>>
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
    /// A scheduler on `gpu` that decodes with `decode`, for tests.
    #[cfg(test)]
    pub fn start_on<F, D>(gpu: Gpu, limits: Limits, decode: D) -> Arc<Self>
    where
        F: Future<Output = Result<Recognition>> + Send + 'static,
        D: Fn(Arc<Vec<f32>>) -> F + Send + Sync + 'static,
    {
        Self::start_with_readiness(gpu, limits, None, move |audio, _| decode(audio))
    }

    /// Starts a scheduler that decodes with `decode` and, when a worker
    /// restart interrupts a decode, waits for `readiness` to retry it once.
    pub fn start_with_readiness<F, D>(
        gpu: Gpu,
        limits: Limits,
        readiness: Option<DecoderReadiness>,
        decode: D,
    ) -> Arc<Self>
    where
        F: Future<Output = Result<Recognition>> + Send + 'static,
        D: Fn(Arc<Vec<f32>>, Attempt) -> F + Send + Sync + 'static,
    {
        let decode: Arc<Decode> = Arc::new(move |audio, attempt| Box::pin(decode(audio, attempt)));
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

    /// The current admission and queue load.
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

    /// Admits a request of kind `work`.
    ///
    /// Fails with [`Error::Busy`] when its slots are full, or for a spoken
    /// prefix while the GPU has other work, and with [`Error::Closed`] once closed.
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
        Ok(Admission::new(Arc::clone(self), slot, work))
    }

    /// Closes the scheduler: new admissions and queued decodes fail with [`Error::Closed`].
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

    /// A scheduler on its own GPU lane that decodes with the synchronous
    /// decoder `initialize` returns, for tests.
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

#[cfg(test)]
#[path = "scheduler_tests.rs"]
mod tests;
