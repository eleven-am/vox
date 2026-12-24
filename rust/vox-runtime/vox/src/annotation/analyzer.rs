//! The annotation worker: one Python bridge process, its request slot and
//! its restarts.

#[cfg(test)]
mod tests;

use std::{io, path::PathBuf, sync::Arc, time::Duration};

use serde::Serialize;
use tokio::{
    sync::{Mutex, Semaphore},
    time::{timeout, timeout_at, Instant},
};

use super::Annotation;
use crate::{speech::Error, speech_context::Bridge};

const MAX_TEXT_BYTES: usize = 64 * 1024;
const DEADLINE: Duration = Duration::from_secs(8);

/// The Python annotation worker, restarted after a failed request, serving
/// one request at a time.
pub(crate) struct Analyzer {
    python: PathBuf,
    script: PathBuf,
    process: Mutex<Option<Bridge>>,
    slot: Arc<Semaphore>,
}

#[derive(Serialize)]
struct Request {
    text: String,
    language: String,
}

impl Analyzer {
    /// Starts the worker running `script` with `python`. Fails when it does
    /// not start.
    pub(crate) async fn start(python: PathBuf, script: PathBuf) -> io::Result<Arc<Self>> {
        let process = Self::open_bridge(&python, &script).await?;
        Ok(Arc::new(Self::new(python, script, Some(process))))
    }

    fn new(python: PathBuf, script: PathBuf, process: Option<Bridge>) -> Self {
        Self {
            python,
            script,
            process: Mutex::new(process),
            slot: Arc::new(Semaphore::new(1)),
        }
    }

    async fn open_bridge(python: &std::path::Path, script: &std::path::Path) -> io::Result<Bridge> {
        Bridge::start(python, script).await.map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("Annotation worker startup failed: {error}"),
            )
        })
    }

    /// Annotates `text`; blank text has an empty annotation. Fails with
    /// [`Error::Invalid`] for text or a language over the limits,
    /// [`Error::Busy`] while another request runs, and
    /// [`Error::Unavailable`] when the worker fails or is shut down.
    pub(crate) async fn annotate(
        self: &Arc<Self>,
        text: &str,
        language: &str,
    ) -> Result<Annotation, Error> {
        if text.len() > MAX_TEXT_BYTES || language.len() > 64 {
            return Err(Error::Invalid(
                "Text or language exceeds the annotation limit",
            ));
        }
        if text.trim().is_empty() {
            return Ok(Annotation::default());
        }
        let slot = Arc::clone(&self.slot).try_acquire_owned().map_err(|_| {
            if self.slot.is_closed() {
                Error::Unavailable
            } else {
                Error::Busy
            }
        })?;
        let analyzer = Arc::clone(self);
        let request = Request {
            text: text.into(),
            language: language.into(),
        };
        tokio::spawn(async move {
            let _slot = slot;
            analyzer.request(request).await
        })
        .await
        .map_err(|_| Error::Internal)?
    }

    /// Annotates `text` until `deadline`, with an empty annotation when
    /// that fails or runs out of time. A request still running at the
    /// deadline keeps the worker until it finishes.
    pub(crate) async fn annotate_live(
        self: &Arc<Self>,
        text: &str,
        language: &str,
        deadline: Instant,
    ) -> Annotation {
        if Instant::now() >= deadline {
            return Annotation::default();
        }
        timeout_at(deadline, self.annotate(text, language))
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or_default()
    }

    async fn request(&self, request: Request) -> Result<Annotation, Error> {
        let mut process = self.process.lock().await;
        if self.slot.is_closed() {
            return Err(Error::Unavailable);
        }
        if process.is_none() {
            *process = Some(
                Self::open_bridge(&self.python, &self.script)
                    .await
                    .map_err(|_| Error::Unavailable)?,
            );
        }
        let bridge = process.as_mut().ok_or(Error::Unavailable)?;
        let reply = timeout(DEADLINE, bridge.request::<Annotation>(&request)).await;
        match reply {
            Ok(Ok(annotation)) if annotation.valid(&request.text) => Ok(annotation),
            _ => {
                bridge.stop().await;
                *process = None;
                Err(Error::Unavailable)
            }
        }
    }

    /// Stops the worker and fails every later request.
    pub(crate) async fn shutdown(&self) {
        self.slot.close();
        if let Some(mut bridge) = self.process.lock().await.take() {
            bridge.stop().await;
        }
    }
}
