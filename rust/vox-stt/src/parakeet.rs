//! Parakeet recognition on its CUDA worker process.

use std::{io, sync::Arc, time::Duration};

use serde::{Deserialize, Serialize};
use tokio::{sync::Mutex, task::JoinHandle, time::timeout};
use vox_runtime::cuda::{
    recovery::{Attempt, Failure, Recovery},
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
    fn clip_token_durations(&mut self, samples: usize) {
        if self.durations.len() != self.offsets.len() {
            self.durations.clear();
            return;
        }
        let end = u32::try_from(samples).expect("MAX_WINDOW_SAMPLES fits in a u32");
        for (&start, duration) in self.offsets.iter().zip(&mut self.durations) {
            *duration = (*duration).min(end.saturating_sub(start));
        }
    }
}

/// The resident Parakeet worker, restarted once after an interruption.
pub(crate) struct CudaWorker {
    connection: Arc<Mutex<Connection>>,
    ready: DecoderReadiness,
    presence: WorkerPresence,
}

struct Connection {
    config: Config,
    worker: Option<Worker>,
    restart: Option<JoinHandle<Result<Worker>>>,
    recovery: Recovery,
    presence: WorkerPresence,
}

impl CudaWorker {
    /// Starts the worker and waits until it is ready.
    pub async fn start(config: &Config) -> Result<Self> {
        let presence = WorkerPresence::default();
        let worker = start_worker(config, &presence).await?;
        let (recovery, ready) = Recovery::running();
        Ok(Self {
            connection: Arc::new(Mutex::new(Connection {
                config: config.clone(),
                worker: Some(worker),
                restart: None,
                recovery,
                presence: presence.clone(),
            })),
            ready,
            presence,
        })
    }

    /// A view of whether the worker is ready, false while it restarts.
    pub fn readiness(&self) -> DecoderReadiness {
        self.ready.clone()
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
        attempt: Attempt,
    ) -> impl std::future::Future<Output = Result<Recognition>> + Send + 'static {
        let connection = Arc::clone(&self.connection);
        async move {
            let samples = audio.len();
            let mut payload = Vec::with_capacity(4 + samples * 4);
            payload.extend((samples as u32).to_le_bytes());
            payload.extend(audio.iter().copied().flat_map(f32::to_le_bytes));
            let mut state = connection.lock().await;
            state.recognize(&payload, samples, attempt).await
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
        attempt: Attempt,
    ) -> Result<Recognition> {
        if self
            .restart
            .as_ref()
            .is_some_and(|restart| restart.is_finished() || self.recovery.is_ready())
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
        let worker = self.worker.take().ok_or(Error::Closed)?;
        let replacement = self
            .recovery
            .replacement(worker, &failure, attempt)
            .await
            .map_err(|cause| Error::Model(format!("{error}; Parakeet {cause}")))?;
        let Some(replacement) = replacement else {
            return Err(Error::Model(error));
        };
        let config = self.config.clone();
        let presence = self.presence.clone();
        self.restart =
            Some(replacement.start(async move { start_worker(&config, &presence).await }));
        Err(Error::WorkerInterrupted(error))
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
