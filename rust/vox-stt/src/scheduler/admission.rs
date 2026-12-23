//! One admitted request's decodes: queued on the GPU at its priority, holding
//! the request's slot, and retried once across a worker restart when allowed.

use std::{sync::Arc, time::Duration};

use tokio::sync::{watch, OwnedSemaphorePermit};
use vox_runtime::{Class, Engine, Outcome};

use super::{Scheduler, Work};
#[cfg(feature = "turn-replay")]
use crate::turn_replay::PauseTrace;
use crate::{parakeet::Recognition, Error, Result, MAX_WINDOW_SAMPLES};

const DECODER_RECOVERY_WAIT: Duration = Duration::from_secs(8);

/// An admitted request; it holds its slot until every clone is dropped.
#[derive(Clone)]
pub(crate) struct Admission {
    scheduler: Arc<Scheduler>,
    slot: Arc<OwnedSemaphorePermit>,
    work: Work,
}

impl Admission {
    pub(super) fn new(scheduler: Arc<Scheduler>, slot: OwnedSemaphorePermit, work: Work) -> Self {
        Self {
            scheduler,
            slot: Arc::new(slot),
            work,
        }
    }

    /// Decodes a live turn window as a priority final, retried once after a
    /// worker restart.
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

    /// Signals `true` once the scheduler closes.
    pub fn closed(&self) -> watch::Receiver<bool> {
        self.scheduler.closed.subscribe()
    }

    /// Shares the admission's slot, keeping it held while the clone lives.
    pub fn hold_slot(&self) -> Arc<OwnedSemaphorePermit> {
        Arc::clone(&self.slot)
    }

    /// Decodes `audio` at the priority of the admitted work.
    pub async fn decode(&mut self, audio: Vec<f32>) -> Result<Recognition> {
        self.decode_inner(
            Arc::new(audio),
            self.work.class(),
            #[cfg(feature = "turn-replay")]
            None,
        )
        .await
    }

    /// Decodes a recording window in the background, retried once after a worker restart.
    pub(crate) async fn decode_recording(&mut self, audio: Vec<f32>) -> Result<Recognition> {
        self.decode_with_recovery(
            audio,
            Class::Background,
            #[cfg(feature = "turn-replay")]
            None,
        )
        .await
    }

    /// Decodes optional audio (evidence or a partial) in the background, without retry.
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
