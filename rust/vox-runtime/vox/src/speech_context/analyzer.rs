//! The analyzer: one in-flight analysis on a restartable worker, with
//! deadlines that deliver a failed context instead of waiting.

use std::{io, path::PathBuf, sync::Arc, time::Duration};

use tokio::{
    sync::{oneshot, watch, Mutex, Semaphore},
    time::{timeout, Instant},
};
use vox_stt::{ContextAudio, RecordingContextAudio, SAMPLE_RATE};

use super::{audio::AnalysisAudio, bridge::Bridge, context::Context};

const REQUEST_DEADLINE: Duration = Duration::from_secs(12);
const RECORDING_DEADLINE: Duration = Duration::from_secs(50);

/// Runs speech context analysis on a worker it restarts after a failure;
/// analyses submitted while one is in flight fail immediately.
pub(crate) struct Analyzer {
    python: PathBuf,
    script: PathBuf,
    process: Mutex<Option<Bridge>>,
    slot: Arc<Semaphore>,
    closed: watch::Sender<bool>,
    request_deadline: Duration,
}

impl Analyzer {
    /// Starts the worker `script` with `python`, failing when it does not
    /// become ready within 30 seconds.
    pub(crate) async fn start(python: PathBuf, script: PathBuf) -> io::Result<Arc<Self>> {
        Self::start_with_deadline(python, script, REQUEST_DEADLINE).await
    }

    async fn start_with_deadline(
        python: PathBuf,
        script: PathBuf,
        request_deadline: Duration,
    ) -> io::Result<Arc<Self>> {
        let process = Bridge::start(&python, &script).await?;
        Ok(Arc::new(Self {
            python,
            script,
            process: Mutex::new(Some(process)),
            slot: Arc::new(Semaphore::new(1)),
            closed: watch::channel(false).0,
            request_deadline,
        }))
    }

    /// Refuses new analyses, fails the one in flight, and stops the worker.
    pub(crate) async fn shutdown(&self) {
        self.slot.close();
        self.closed.send_replace(true);
        if let Some(mut bridge) = self.process.lock().await.take() {
            bridge.stop().await;
        }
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
                let context = analyzer.analyze(audio, request_deadline).await;
                drop(slot);
                let _ = sender.send(context);
            });
        }
        Pending {
            receiver,
            deadline: Instant::now() + budget,
        }
    }

    async fn analyze(&self, audio: AnalysisAudio, request_deadline: Duration) -> Context {
        let mut closed = self.closed.subscribe();
        let result = tokio::select! {
            biased;
            _ = closed.wait_for(|closed| *closed) => return Context::failed(),
            result = self.request(audio, request_deadline) => result,
        };
        result.unwrap_or_else(|_| Context::failed())
    }

    async fn request(
        &self,
        audio: AnalysisAudio,
        request_deadline: Duration,
    ) -> io::Result<Context> {
        let recording_deadline = matches!(&audio, AnalysisAudio::Recording(_))
            .then(|| Instant::now() + request_deadline);
        let (start, samples) = audio.sample_span();
        let offset_ms = start.saturating_mul(1000) / u64::from(SAMPLE_RATE);
        let end_ms = start
            .saturating_add(samples)
            .saturating_mul(1000)
            .div_ceil(u64::from(SAMPLE_RATE));
        let file = audio.prepare().await?;
        let mut process = self.process.lock().await;
        if *self.closed.borrow() {
            return Err(io::Error::other("speech context analyzer is closed"));
        }
        if process.is_none() {
            let start = Bridge::start(&self.python, &self.script);
            let bridge = if let Some(deadline) = recording_deadline {
                tokio::time::timeout_at(deadline, start)
                    .await
                    .map_err(io::Error::other)??
            } else {
                start.await?
            };
            *process = Some(bridge);
        }
        let bridge = process.as_mut().unwrap();
        let remaining = recording_deadline.map_or(request_deadline, |deadline| {
            deadline.saturating_duration_since(Instant::now())
        });
        let result = timeout(
            remaining,
            bridge.analyze(file.path(), offset_ms, file.is_recording()),
        )
        .await;
        match result {
            Ok(Ok(context)) if context.valid(offset_ms, end_ms) => Ok(context),
            _ => {
                bridge.stop().await;
                *process = None;
                Err(io::Error::other(
                    "speech context worker did not return valid results",
                ))
            }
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
