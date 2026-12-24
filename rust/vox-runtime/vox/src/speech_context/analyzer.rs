//! The analyzer: one in-flight analysis on the native models, with deadlines
//! that deliver a failed context instead of waiting.

use std::{io, path::Path, sync::Arc, time::Duration};

use tokio::{
    sync::{oneshot, watch, OwnedSemaphorePermit, Semaphore},
    time::{timeout, Instant},
};
use vox_stt::{ContextAudio, RecordingContextAudio};

use super::{audio::AnalysisAudio, context::Context, models::Models};

const REQUEST_DEADLINE: Duration = Duration::from_secs(12);
const RECORDING_DEADLINE: Duration = Duration::from_secs(50);

/// Runs speech context analysis on the native models; analyses submitted
/// while one is in flight fail immediately.
pub(crate) struct Analyzer {
    models: Arc<Models>,
    slot: Arc<Semaphore>,
    closed: watch::Sender<bool>,
    request_deadline: Duration,
}

impl Analyzer {
    /// Loads the speech-context models from `directory`, failing when a model
    /// file is missing or unusable.
    pub(crate) async fn start(directory: &Path) -> io::Result<Arc<Self>> {
        Self::start_with_deadline(directory, REQUEST_DEADLINE).await
    }

    async fn start_with_deadline(
        directory: &Path,
        request_deadline: Duration,
    ) -> io::Result<Arc<Self>> {
        let directory = directory.to_path_buf();
        let models = tokio::task::spawn_blocking(move || Models::load(&directory))
            .await
            .map_err(io::Error::other)?
            .map_err(io::Error::other)?;
        Ok(Arc::new(Self {
            models: Arc::new(models),
            slot: Arc::new(Semaphore::new(1)),
            closed: watch::channel(false).0,
            request_deadline,
        }))
    }

    /// Refuses new analyses and fails the one in flight.
    pub(crate) fn shutdown(&self) {
        self.slot.close();
        self.closed.send_replace(true);
    }

    /// Starts analysing one turn's audio within the live metadata budget;
    /// `None` audio, or a busy analyzer, yields a failed context.
    pub(crate) fn submit_live(self: &Arc<Self>, audio: Option<ContextAudio>) -> Pending {
        self.submit(audio, crate::speech::LIVE_METADATA_BUDGET)
    }

    /// The context of a whole recording, or a failed context after 50 seconds.
    pub(crate) async fn analyze_recording(
        self: &Arc<Self>,
        audio: Option<RecordingContextAudio>,
    ) -> Context {
        let mut pending = self.submit_analysis(
            audio.map(AnalysisAudio::Recording),
            RECORDING_DEADLINE,
            RECORDING_DEADLINE,
        );
        Pending::ready(Some(&mut pending)).await
    }

    fn submit(self: &Arc<Self>, audio: Option<ContextAudio>, budget: Duration) -> Pending {
        self.submit_analysis(
            audio.map(AnalysisAudio::Live),
            budget,
            self.request_deadline,
        )
    }

    fn submit_analysis(
        self: &Arc<Self>,
        audio: Option<AnalysisAudio>,
        budget: Duration,
        request_deadline: Duration,
    ) -> Pending {
        let (sender, receiver) = oneshot::channel();
        if let (Some(audio), Ok(slot)) = (audio, self.slot.clone().try_acquire_owned()) {
            let analyzer = Arc::clone(self);
            tokio::spawn(async move {
                let context = analyzer.analyze(audio, request_deadline, slot).await;
                let _ = sender.send(context);
            });
        }
        Pending {
            receiver,
            deadline: Instant::now() + budget,
        }
    }

    async fn analyze(
        &self,
        audio: AnalysisAudio,
        request_deadline: Duration,
        slot: OwnedSemaphorePermit,
    ) -> Context {
        let mut closed = self.closed.subscribe();
        tokio::select! {
            biased;
            _ = closed.wait_for(|closed| *closed) => Context::failed(),
            context = self.run(audio, request_deadline, slot) => context,
        }
    }

    /// Runs the analysis on a blocking thread. The thread keeps `slot` until
    /// it finishes, so an analysis that outlives its deadline still counts as
    /// in flight.
    async fn run(
        &self,
        audio: AnalysisAudio,
        request_deadline: Duration,
        slot: OwnedSemaphorePermit,
    ) -> Context {
        let models = Arc::clone(&self.models);
        let analysis = tokio::task::spawn_blocking(move || {
            let _slot = slot;
            models.analyze(audio)
        });
        match timeout(request_deadline, analysis).await {
            Ok(Ok(Ok(context))) => context,
            Ok(Ok(Err(error))) => {
                tracing::warn!("Speech context analysis failed: {error}");
                Context::failed()
            }
            _ => Context::failed(),
        }
    }
}

/// A submitted analysis and the time its context is due.
pub(crate) struct Pending {
    receiver: oneshot::Receiver<Context>,
    deadline: Instant,
}

impl Pending {
    /// The context once delivered, or a failed one at its deadline; without a
    /// pending analysis it never completes, so it can sit in a `select!`.
    pub(crate) async fn ready(pending: Option<&mut Self>) -> Context {
        let Some(pending) = pending else {
            return std::future::pending().await;
        };
        match tokio::time::timeout_at(pending.deadline, &mut pending.receiver).await {
            Ok(Ok(context)) => context,
            _ => Context::failed(),
        }
    }
}

#[cfg(test)]
mod tests;
