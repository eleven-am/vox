//! The analyzer: one in-flight analysis on the native models, with deadlines
//! that deliver a failed context instead of waiting.

use std::{io, path::Path, sync::Arc, time::Duration};

use tokio::{
    sync::{oneshot, watch, OwnedSemaphorePermit, Semaphore},
    time::{sleep_until, Instant},
};
use vox_stt::{ContextAudio, RecordingContextAudio};

use super::{audio::AnalysisAudio, cancellation::Cancellation, context::Context, models::Models};

const RECORDING_DEADLINE: Duration = Duration::from_secs(50);

/// Runs speech context analysis on the native models; analyses submitted
/// while one is in flight fail immediately. An analysis still running at its
/// deadline, or at shutdown, is cancelled and frees its place.
pub(crate) struct Analyzer {
    models: Arc<Models>,
    slot: Arc<Semaphore>,
    closed: watch::Sender<bool>,
}

impl Analyzer {
    /// Loads the speech-context models from `directory`, failing when a model
    /// file is missing or unusable.
    pub(crate) async fn start(directory: &Path) -> io::Result<Arc<Self>> {
        let directory = directory.to_path_buf();
        let models = tokio::task::spawn_blocking(move || Models::load(&directory))
            .await
            .map_err(io::Error::other)?
            .map_err(io::Error::other)?;
        Ok(Arc::new(Self {
            models: Arc::new(models),
            slot: Arc::new(Semaphore::new(1)),
            closed: watch::channel(false).0,
        }))
    }

    /// Refuses new analyses and cancels the one in flight, which fails and
    /// frees its place at its next model window.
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
        let mut pending =
            self.submit_analysis(audio.map(AnalysisAudio::Recording), RECORDING_DEADLINE);
        Pending::ready(Some(&mut pending)).await
    }

    fn submit(self: &Arc<Self>, audio: Option<ContextAudio>, budget: Duration) -> Pending {
        self.submit_analysis(audio.map(AnalysisAudio::Live), budget)
    }

    fn submit_analysis(
        self: &Arc<Self>,
        audio: Option<AnalysisAudio>,
        budget: Duration,
    ) -> Pending {
        let (sender, receiver) = oneshot::channel();
        let deadline = Instant::now() + budget;
        if let (Some(audio), Ok(slot)) = (audio, self.slot.clone().try_acquire_owned()) {
            let analyzer = Arc::clone(self);
            tokio::spawn(async move {
                let context = analyzer.analyze(audio, deadline, slot).await;
                let _ = sender.send(context);
            });
        }
        Pending { receiver, deadline }
    }

    /// Analyses `audio` on a blocking thread that holds `slot` until it
    /// returns. The thread is cancelled at `deadline` and at shutdown, so a
    /// late analysis stops at its next model window instead of holding the
    /// slot to the end of the audio.
    async fn analyze(
        &self,
        audio: AnalysisAudio,
        deadline: Instant,
        slot: OwnedSemaphorePermit,
    ) -> Context {
        let cancellation = Cancellation::default();
        let models = Arc::clone(&self.models);
        let thread_cancellation = cancellation.clone();
        let analysis = tokio::task::spawn_blocking(move || {
            let _slot = slot;
            models.analyze(audio, &thread_cancellation)
        });
        let mut closed = self.closed.subscribe();
        tokio::select! {
            biased;
            _ = closed.wait_for(|closed| *closed) => {
                cancellation.cancel();
                Context::failed()
            }
            _ = sleep_until(deadline) => {
                cancellation.cancel();
                Context::failed()
            }
            finished = analysis => match finished {
                Ok(Ok(context)) => context,
                Ok(Err(error)) => {
                    tracing::warn!("Speech context analysis failed: {error}");
                    Context::failed()
                }
                Err(error) => {
                    tracing::warn!("Speech context analysis thread failed: {error}");
                    Context::failed()
                }
            },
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
