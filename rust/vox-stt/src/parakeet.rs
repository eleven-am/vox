//! Parakeet recognition on its CUDA worker process.

use std::{io, sync::Arc, time::Duration};

use serde::{Deserialize, Serialize};
use tokio::{
    sync::{watch, Mutex},
    task::JoinHandle,
    time::timeout,
};
use vox_runtime::cuda::{
    recovery::{Failure, RestartBudget, WorkerState},
    Worker, WorkerPresence,
};

use crate::{Config, Error, Result};

const DECODE_DEADLINE: Duration = Duration::from_secs(20);

/// Parakeet's transcript of one window, with token offsets and durations in
/// samples from the window's start.
#[derive(Debug, Deserialize, Serialize)]
pub(crate) struct Recognition {
    /// The window's transcript.
    pub text: String,
    /// The transcript's tokens.
    pub tokens: Vec<String>,
    /// Each token's start in samples from the window's start.
    pub offsets: Vec<u32>,
    /// Each token's length in samples, or empty when the worker gave none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub durations: Vec<u32>,
}

impl Recognition {
    /// Clips each token to the window and discards durations only when their count is wrong.
    fn validate_token_durations(&mut self, samples: usize) {
        if self.durations.len() != self.offsets.len() {
            self.durations.clear();
            return;
        }
        let end = u32::try_from(samples).unwrap_or(u32::MAX);
        for (&start, duration) in self.offsets.iter().zip(&mut self.durations) {
            *duration = (*duration).min(end.saturating_sub(start));
        }
    }
}

/// The resident Parakeet worker, restarted once after an interruption.
pub(crate) struct CudaWorker {
    connection: Arc<Mutex<Connection>>,
    ready: watch::Sender<WorkerState>,
    presence: WorkerPresence,
}

struct Connection {
    config: Config,
    worker: Option<Worker>,
    restart: Option<JoinHandle<Result<Worker>>>,
    recovery: RestartBudget,
    presence: WorkerPresence,
}

impl CudaWorker {
    /// Starts the worker and waits until it is ready.
    pub async fn start(config: &Config) -> Result<Self> {
        let presence = WorkerPresence::default();
        let worker = start_worker(config, &presence).await?;
        Ok(Self {
            connection: Arc::new(Mutex::new(Connection {
                config: config.clone(),
                worker: Some(worker),
                restart: None,
                recovery: RestartBudget::default(),
                presence: presence.clone(),
            })),
            ready: watch::channel(WorkerState::Ready).0,
            presence,
        })
    }

    /// A view of whether the worker is ready, false while it restarts.
    pub fn readiness(&self) -> DecoderReadiness {
        DecoderReadiness::observe(&self.ready)
    }

    /// The worker process's residency report.
    pub fn presence(&self) -> WorkerPresence {
        self.presence.clone()
    }

    /// Recognizes one window of 16 kHz audio, restarting the worker once if
    /// it was interrupted.
    pub fn recognize(
        &self,
        audio: Arc<Vec<f32>>,
    ) -> impl std::future::Future<Output = Result<Recognition>> + Send + 'static {
        let connection = Arc::clone(&self.connection);
        let ready = self.ready.clone();
        async move {
            let samples = audio.len();
            let mut payload = Vec::with_capacity(4 + samples * 4);
            payload.extend((samples as u32).to_le_bytes());
            payload.extend(audio.iter().copied().flat_map(f32::to_le_bytes));
            let mut state = connection.lock().await;
            state.recognize(&payload, samples, &ready).await
        }
    }
}

pub(crate) use vox_runtime::cuda::recovery::Readiness as DecoderReadiness;

async fn start_worker(config: &Config, presence: &WorkerPresence) -> Result<Worker> {
    Worker::start_tracked(
        &config.cuda_worker,
        vec![
            config.parakeet_directory.clone().into_os_string(),
            config.cuda_warmup_wav.clone().into_os_string(),
        ],
        config.cuda_device,
        presence,
    )
    .await
    .map_err(|error| Error::Model(error.to_string()))
}

impl Connection {
    async fn recognize(
        &mut self,
        payload: &[u8],
        samples: usize,
        ready: &watch::Sender<WorkerState>,
    ) -> Result<Recognition> {
        if self
            .restart
            .as_ref()
            .is_some_and(|restart| restart.is_finished() || *ready.borrow() == WorkerState::Ready)
        {
            let restart = self.restart.take().unwrap();
            self.worker = Some(
                restart
                    .await
                    .map_err(|error| Error::Model(error.to_string()))??,
            );
        }
        if self.restart.is_some() {
            return Err(Error::WorkerInterrupted("Parakeet is recovering".into()));
        }
        let Some(worker) = self.worker.as_mut() else {
            return Err(Error::Closed);
        };
        let failure = match timeout(DECODE_DEADLINE, worker.request::<Recognition>(payload)).await {
            Ok(Ok(result)) if valid_result(&result, samples) => {
                self.recovery.succeeded();
                ready.send_replace(WorkerState::Ready);
                return Ok(result);
            }
            Ok(Ok(_)) => Failure::Broken(io::Error::other(
                "CUDA worker sent an invalid transcript reply",
            )),
            Ok(Err(error)) => Failure::classify(error),
            Err(_) => Failure::Interrupted(io::Error::new(
                io::ErrorKind::TimedOut,
                "CUDA decode exceeded its deadline",
            )),
        };
        let error = match &failure {
            Failure::Rejected(reason) => return Err(Error::Rejected(reason.clone())),
            Failure::Interrupted(error) | Failure::Broken(error) => error.to_string(),
        };
        ready.send_replace(WorkerState::Restarting);
        let reaped = worker.stop_and_reap().await;
        self.worker.take();
        if self.recovery.allows_restart(&failure, reaped) {
            let config = self.config.clone();
            let ready = ready.clone();
            let presence = self.presence.clone();
            self.restart = Some(tokio::spawn(async move {
                WorkerState::report(&ready, start_worker(&config, &presence).await)
            }));
            return Err(Error::WorkerInterrupted(error));
        }
        if !reaped {
            return Err(Error::Model(format!(
                "{error}; Parakeet worker termination was not confirmed"
            )));
        }
        Err(Error::Model(error))
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        if let Some(restart) = self.restart.take() {
            restart.abort();
        }
    }
}

/// Whether the tokens and their offsets agree and stay inside the window.
fn valid_result(result: &Recognition, samples: usize) -> bool {
    result.tokens.len() == result.offsets.len()
        && result.offsets.windows(2).all(|pair| pair[0] <= pair[1])
        && result
            .offsets
            .last()
            .is_none_or(|last| *last as usize <= samples)
}

mod engine;
mod worker;

#[doc(hidden)]
pub use self::worker::run_cuda_worker;

#[cfg(all(test, unix))]
#[path = "parakeet_tests.rs"]
mod tests;
