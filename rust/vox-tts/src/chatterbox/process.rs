//! The Chatterbox worker process: starting it when memory allows, rendering a
//! phrase, and stopping or restarting it after a failure.

use std::{io, sync::Arc};

use tokio::time::{timeout, Instant};
use vox_runtime::cuda::{
    headroom::{available_ram_mib, available_vram_mib},
    recovery::{Failure, RestartBudget},
    Worker, WorkerPresence,
};

use super::{ChatterboxConfig, LOAD_RETRY_DELAY, MAX_SAMPLES, SAMPLE_RATE, SYNTHESIS_DEADLINE};
use crate::{Error, Pcm, Result};

/// The worker process and its load, retry and recovery state.
pub(super) struct ChatterboxWorker {
    pub(super) config: ChatterboxConfig,
    process: Option<Worker>,
    pub(super) phrase_leases: Arc<()>,
    retry_at: Option<Instant>,
    recovery: RestartBudget,
    unreaped: bool,
    presence: WorkerPresence,
    #[cfg(test)]
    pub(super) fake_headroom: bool,
}

impl ChatterboxWorker {
    pub(super) fn new(config: ChatterboxConfig, presence: WorkerPresence) -> Self {
        Self {
            config,
            process: None,
            phrase_leases: Arc::new(()),
            retry_at: None,
            recovery: RestartBudget::default(),
            unreaped: false,
            presence,
            #[cfg(test)]
            fake_headroom: false,
        }
    }

    /// Stops the loaded worker; returns whether one was running.
    pub(super) async fn stop_process(&mut self) -> Result<bool> {
        let Some(process) = self.process.as_mut() else {
            return Ok(false);
        };
        if !process.stop_and_reap().await {
            self.unreaped = true;
            return Err(Error::WorkerUnavailable(
                "Chatterbox worker termination was not confirmed".into(),
            ));
        }
        self.process.take();
        self.unreaped = false;
        Ok(true)
    }

    pub(super) async fn ensure_started(&mut self) -> Result<()> {
        if self.unreaped {
            return Err(Error::WorkerUnavailable(
                "Chatterbox worker termination was not confirmed".into(),
            ));
        }
        if self.process.is_some() {
            return Ok(());
        }
        if self.retry_at.is_some_and(|retry| Instant::now() < retry) {
            return Err(Error::Busy);
        }
        let result = self.start_with_headroom().await;
        match result {
            Ok(worker) => {
                self.process = Some(worker);
                self.retry_at = None;
                Ok(())
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                self.retry_at = Some(Instant::now() + LOAD_RETRY_DELAY);
                Err(Error::Busy)
            }
            Err(error) => {
                self.retry_at = Some(Instant::now() + LOAD_RETRY_DELAY);
                Err(Error::WorkerInterrupted(format!(
                    "Chatterbox startup: {error}"
                )))
            }
        }
    }

    async fn start_with_headroom(&self) -> io::Result<Worker> {
        let config = &self.config;
        #[cfg(test)]
        let fake_headroom = self.fake_headroom;
        #[cfg(not(test))]
        let fake_headroom = false;
        if !fake_headroom {
            let vram = available_vram_mib(config.cuda_device).await?;
            let ram = available_ram_mib()?;
            config.require_headroom(vram, ram)?;
        }
        Worker::start_tracked(
            &config.cuda_worker,
            vec![
                config.model_directory.clone().into_os_string(),
                config.cuda_device.to_string().into(),
            ],
            config.cuda_device,
            &self.presence,
        )
        .await
    }

    pub(super) async fn synthesize(&mut self, payload: &[u8]) -> Result<Pcm> {
        if self.unreaped {
            return Err(Error::Model(
                "Chatterbox worker termination was not confirmed".into(),
            ));
        }
        let Some(process) = self.process.as_mut() else {
            return Err(Error::WorkerInterrupted(
                "Chatterbox worker is unavailable for this phrase".into(),
            ));
        };
        let failure = match timeout(
            SYNTHESIS_DEADLINE,
            process.request_audio(payload, MAX_SAMPLES),
        )
        .await
        {
            Ok(Ok(mut samples)) if Pcm::valid_samples(&samples, MAX_SAMPLES) => {
                self.recovery.succeeded();
                for sample in &mut samples {
                    *sample = sample.clamp(-1.0, 1.0);
                }
                return Ok(Pcm {
                    samples,
                    sample_rate: SAMPLE_RATE,
                });
            }
            Ok(Ok(_)) => Failure::Broken(io::Error::other("Chatterbox returned invalid audio")),
            Ok(Err(error)) => Failure::classify(error),
            Err(_) => Failure::Interrupted(io::Error::new(
                io::ErrorKind::TimedOut,
                "Chatterbox exceeded the synthesis deadline",
            )),
        };
        let error = match &failure {
            Failure::Rejected(reason) => return Err(Error::Rejected(reason.clone())),
            Failure::Interrupted(error) | Failure::Broken(error) => error.to_string(),
        };
        let reaped = self.stop_process().await.is_ok_and(|stopped| stopped);
        if self.recovery.allows_restart(&failure, reaped) {
            Err(Error::WorkerInterrupted(error))
        } else if !reaped {
            Err(Error::Model(format!(
                "{error}; Chatterbox worker termination was not confirmed"
            )))
        } else {
            Err(Error::Model(error))
        }
    }
}
