//! The Kokoro preset-voice adapter.
//!
//! Text is phonemized by eSpeak NG (`phonemes`) for the preset's dialect
//! (`presets`), and each piece is rendered by a resident CUDA worker process
//! (`worker`) that the adapter restarts once after an interruption
//! (`synthesis`).

mod phonemes;
mod presets;
mod synthesis;
mod worker;

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use tokio::sync::{watch, Mutex};
use vox_runtime::{
    cuda::{
        recovery::{Readiness, WorkerState},
        ResidentWorker, Worker, WorkerPresence, MAX_SYNTHESIS_SECONDS,
    },
    Engine, Gpu,
};

use crate::{Error, Result, Tts};

use self::{phonemes::validate_frontend, synthesis::KokoroWorker};

#[doc(hidden)]
pub use self::worker::run_kokoro_worker;

pub(crate) const SAMPLE_RATE: u32 = 24_000;
pub(crate) const MAX_PCM_SAMPLES: usize = (MAX_SYNTHESIS_SECONDS * SAMPLE_RATE) as usize;
const MAX_IPA: usize = 220;
/// The model name Kokoro is served as.
pub const KOKORO_MODEL: &str = "kokoro-tts:v1.0";

/// Where the Kokoro worker and model live.
#[derive(Clone)]
pub struct KokoroConfig {
    /// The CUDA worker executable.
    pub cuda_worker: PathBuf,
    /// The directory holding the model files.
    pub model_directory: PathBuf,
    /// The CUDA device ordinal.
    pub cuda_device: u32,
}

/// The Kokoro adapter: one resident worker shared by every request.
pub struct Kokoro {
    worker: Mutex<KokoroWorker>,
    ready: watch::Sender<WorkerState>,
    presence: WorkerPresence,
}

/// One phonemized piece of at most 220 IPA codepoints, as sent to the worker.
#[derive(Clone, Deserialize, Serialize)]
pub struct KokoroPiece {
    speaker: i32,
    speed: f32,
    phonemes: String,
}

impl Tts<Kokoro> {
    /// Loads Kokoro on the GPU's synthesis lane and wraps it in a service.
    ///
    /// Fails when eSpeak NG cannot phonemize a served dialect or the worker
    /// does not start.
    pub fn start_on(gpu: Gpu, config: KokoroConfig) -> Result<Self> {
        let kokoro =
            gpu.prepare(Engine::Synthesis, async move { Kokoro::load(config).await })??;
        Self::new(gpu, kokoro)
    }

    /// Whether the service is open and its worker is serving.
    pub fn is_ready(&self) -> bool {
        self.load().gpu.available
            && self
                .adapter()
                .is_some_and(|adapter| adapter.readiness().is_ready())
    }

    /// A snapshot of the resident worker, with its RSS when `include_rss`.
    pub fn resident_worker(&self, include_rss: bool) -> Option<ResidentWorker> {
        self.adapter()?.presence.snapshot(include_rss)
    }
}

impl Kokoro {
    pub(crate) fn readiness(&self) -> Readiness {
        Readiness::observe(&self.ready)
    }

    async fn load(config: KokoroConfig) -> Result<Self> {
        validate_frontend().await?;
        let presence = WorkerPresence::default();
        let process = start_worker(&config, &presence).await?;
        Ok(Self {
            ready: watch::channel(WorkerState::Ready).0,
            presence,
            worker: Mutex::new(KokoroWorker::new(config, process)),
        })
    }
}

async fn start_worker(config: &KokoroConfig, presence: &WorkerPresence) -> Result<Worker> {
    Worker::start_tracked(
        &config.cuda_worker,
        vec![config.model_directory.clone().into_os_string()],
        config.cuda_device,
        presence,
    )
    .await
    .map_err(Error::from)
}

#[cfg(all(test, target_os = "linux"))]
#[path = "kokoro_tests.rs"]
mod tests;
