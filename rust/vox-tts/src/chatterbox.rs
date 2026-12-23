//! The Chatterbox Turbo voice-cloning adapter.
//!
//! The adapter loads its CUDA worker on demand when memory allows (`process`),
//! unloads it after an idle period (`idle`), and renders one phrase per
//! request against the caller's reference voice (`synthesis`).

mod idle;
mod process;
mod synthesis;

use std::{io, path::PathBuf, sync::Arc, time::Duration};

use tokio::{
    sync::{watch, Mutex},
    task::JoinHandle,
    time::Instant,
};
use vox_runtime::cuda::{
    reference::GenerationParams, ResidentWorker, WorkerPresence, MAX_SYNTHESIS_SECONDS,
};

use crate::{Error, ReferenceVoice, Result};

use self::process::ChatterboxWorker;

/// The model name Chatterbox Turbo is served as.
pub const CHATTERBOX_MODEL: &str = "chatterbox-tts-turbo:0.1.7";
const SAMPLE_RATE: u32 = 24_000;
const MAX_SAMPLES: usize = (MAX_SYNTHESIS_SECONDS * SAMPLE_RATE) as usize;
const SYNTHESIS_DEADLINE: Duration = Duration::from_secs(30);
const LOAD_RETRY_DELAY: Duration = Duration::from_secs(10);

/// Where the Chatterbox worker and model live and when it may load.
#[derive(Clone)]
pub struct ChatterboxConfig {
    /// The CUDA worker executable.
    pub cuda_worker: PathBuf,
    /// The directory holding the model files.
    pub model_directory: PathBuf,
    /// The CUDA device ordinal.
    pub cuda_device: u32,
    /// Free VRAM, in MiB, required before the worker loads.
    pub minimum_free_vram_mib: u64,
    /// Free RAM, in MiB, required before the worker loads.
    pub minimum_free_ram_mib: u64,
    /// How long an idle worker stays loaded; `None` keeps it loaded.
    pub idle_timeout: Option<Duration>,
}

/// The Chatterbox adapter: one on-demand worker shared by every request.
pub struct Chatterbox {
    worker: Arc<Mutex<ChatterboxWorker>>,
    activity: watch::Sender<Option<Instant>>,
    reaper: JoinHandle<()>,
    presence: WorkerPresence,
}

/// One phrase prepared for synthesis.
///
/// It holds a lease that keeps the worker from unloading for idleness until
/// the phrase is rendered or dropped.
pub struct ChatterboxPhrase {
    text: String,
    speed: f32,
    generation: GenerationParams,
    reference: ReferenceVoice,
    worker_lease: Arc<()>,
}

impl Chatterbox {
    /// Creates the Chatterbox adapter without loading its worker.
    ///
    /// The worker loads on first use and unloads after `idle_timeout`. With no
    /// idle timeout the worker is kept warm: loading starts in the background at
    /// once and the worker is never unloaded for idleness. A failed background
    /// load is logged and retried by the next request, which reports the
    /// failure. Fails if a path is empty, a memory limit is zero or the idle
    /// limit is under one second.
    pub fn new(config: ChatterboxConfig) -> Result<Self> {
        if config.cuda_worker.as_os_str().is_empty()
            || config.model_directory.as_os_str().is_empty()
        {
            return Err(Error::Invalid(
                "Chatterbox worker and model paths are required",
            ));
        }
        if config.minimum_free_vram_mib == 0
            || config.minimum_free_ram_mib == 0
            || config
                .idle_timeout
                .is_some_and(|idle| idle < Duration::from_secs(1))
        {
            return Err(Error::Invalid(
                "Chatterbox needs positive memory limits and an idle limit of at least one second",
            ));
        }
        let runtime = tokio::runtime::Handle::try_current()
            .map_err(|_| Error::Invalid("Chatterbox requires a Tokio runtime"))?;
        let presence = WorkerPresence::default();
        let keep_warm = config.idle_timeout.is_none();
        let worker = Arc::new(Mutex::new(ChatterboxWorker::new(config, presence.clone())));
        let (activity, idle) = watch::channel(None);
        let reaper = runtime.spawn(idle::reap_idle(Arc::downgrade(&worker), idle));
        let chatterbox = Self {
            worker,
            activity,
            reaper,
            presence,
        };
        if keep_warm {
            chatterbox.warm();
        }
        Ok(chatterbox)
    }

    /// Starts loading the worker in the background, as a first request would.
    ///
    /// A loaded worker then follows the usual idle policy. A failed load is
    /// logged as a warning and retried by the next request, which reports the
    /// failure.
    pub fn warm(&self) {
        let worker = Arc::clone(&self.worker);
        let activity = self.activity.clone();
        tokio::spawn(async move {
            let mut worker = worker.lock().await;
            match worker.ensure_started().await {
                Ok(()) => {
                    activity.send_replace(worker.config.idle_deadline());
                }
                Err(error) => tracing::warn!("Failed to preload {CHATTERBOX_MODEL}: {error}"),
            }
        });
    }
}

impl crate::Tts<Chatterbox> {
    /// Starts loading the Chatterbox worker in the background.
    pub fn warm(&self) {
        if let Some(adapter) = self.adapter() {
            adapter.warm();
        }
    }

    /// A snapshot of the loaded worker, with its RSS when `include_rss`.
    pub fn resident_worker(&self, include_rss: bool) -> Option<ResidentWorker> {
        self.adapter()?.presence.snapshot(include_rss)
    }

    /// Unloads the worker now if no request holds or awaits it.
    ///
    /// Returns whether a worker was unloaded; fails with
    /// [`Error::WorkerUnavailable`] when its termination is not confirmed.
    pub async fn evict_idle(&self) -> Result<bool> {
        let Some(idle) = self.reserve_idle() else {
            return Ok(false);
        };
        let Some(adapter) = self.adapter() else {
            return Ok(false);
        };
        tokio::spawn(async move {
            let _idle = idle;
            let mut worker = adapter.worker.lock().await;
            if Arc::strong_count(&worker.phrase_leases) > 1 {
                return Ok(false);
            }
            let evicted = worker.stop_process().await?;
            if evicted {
                adapter.activity.send_replace(None);
            }
            Ok(evicted)
        })
        .await
        .map_err(|error| Error::WorkerUnavailable(error.to_string()))?
    }
}

impl ChatterboxConfig {
    /// The default configuration: 6 GiB VRAM, 3 GiB RAM and a five-minute idle limit.
    pub fn new(cuda_worker: PathBuf, model_directory: PathBuf, cuda_device: u32) -> Self {
        Self {
            cuda_worker,
            model_directory,
            cuda_device,
            minimum_free_vram_mib: 6 * 1024,
            minimum_free_ram_mib: 3 * 1024,
            idle_timeout: Some(Duration::from_secs(300)),
        }
    }

    /// When a worker last used now becomes idle enough to unload, if ever.
    /// An idle limit too long for the clock to represent never unloads it.
    fn idle_deadline(&self) -> Option<Instant> {
        self.idle_timeout
            .and_then(|idle| Instant::now().checked_add(idle))
    }

    fn require_headroom(&self, vram_mib: u64, ram_mib: u64) -> io::Result<()> {
        if vram_mib >= self.minimum_free_vram_mib && ram_mib >= self.minimum_free_ram_mib {
            Ok(())
        } else {
            Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "not enough measured memory to load Chatterbox",
            ))
        }
    }
}

impl Drop for Chatterbox {
    fn drop(&mut self) {
        self.reaper.abort();
    }
}

#[cfg(all(test, unix))]
#[path = "chatterbox_tests.rs"]
mod tests;
