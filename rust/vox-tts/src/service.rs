//! The synthesis service: admission and capacity for one adapter, and the
//! streams a caller writes text into and reads audio from.
//!
//! Requests are checked in `validation`, a request's text and audio flow
//! through the halves in `stream`, and each request's worker renders its
//! text in `pipeline`.

mod pipeline;
mod stream;
mod validation;

use std::sync::Arc;

use tokio::sync::{mpsc, watch, OwnedRwLockWriteGuard, RwLock, Semaphore, TryAcquireError};
use tracing::Instrument;
use unicode_segmentation::UnicodeSegmentation;
use vox_runtime::{Engine, Gpu, QueueLoad};

use crate::{text::valid_input, Capabilities, Error, Kokoro, Request, Result, Synthesizer, Usage};

pub use self::stream::{Synthesis, TextInput};

const INPUT_PACKETS: usize = 4;
const OUTPUT_PACKETS: usize = 4;
const MAX_REPLY_JOBS: usize = 8;
const MAX_ARTICLE_JOBS: usize = 2;
const MAX_INLINE_BYTES: usize = 1024 * 1024;

/// How much of the service's capacity is in use.
#[derive(Clone, Copy, Debug)]
pub struct Load {
    /// Reply syntheses running, of at most 8.
    pub replies: usize,
    /// Article syntheses running, of at most 2.
    pub articles: usize,
    /// The shared GPU queue's synthesis load.
    pub gpu: QueueLoad,
}

/// A synthesis service around one adapter; clones share it.
pub struct Tts<A: Synthesizer> {
    state: Arc<State<A>>,
}

impl<A: Synthesizer> Clone for Tts<A> {
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
        }
    }
}

struct State<A> {
    gpu: Gpu,
    adapter: std::sync::Mutex<Option<Arc<A>>>,
    capabilities: Capabilities,
    replies: Arc<Semaphore>,
    articles: Arc<Semaphore>,
    closed: watch::Sender<bool>,
    admission: Arc<RwLock<()>>,
}

impl<A> State<A> {
    /// Removes the adapter from admission before notifying callers of shutdown.
    fn close(&self) {
        let adapter = self.adapter.lock().unwrap().take();
        self.closed.send_replace(true);
        drop(adapter);
    }
}

impl<A: Synthesizer> Tts<A> {
    pub(crate) fn adapter(&self) -> Option<Arc<A>> {
        self.state.adapter.lock().unwrap().clone()
    }

    /// Wraps `adapter`; fails with [`Error::Invalid`] for a sample rate outside 8–48 kHz.
    pub fn new(gpu: Gpu, adapter: A) -> Result<Self> {
        let capabilities = adapter.capabilities();
        if !(8_000..=48_000).contains(&capabilities.sample_rate) {
            return Err(Error::Invalid("unsupported adapter sample rate"));
        }
        Ok(Self {
            state: Arc::new(State {
                gpu,
                capabilities,
                adapter: std::sync::Mutex::new(Some(Arc::new(adapter))),
                replies: Arc::new(Semaphore::new(MAX_REPLY_JOBS)),
                articles: Arc::new(Semaphore::new(MAX_ARTICLE_JOBS)),
                closed: watch::channel(false).0,
                admission: Arc::new(RwLock::new(())),
            }),
        })
    }

    /// What the adapter can synthesize.
    pub fn capabilities(&self) -> &Capabilities {
        &self.state.capabilities
    }

    /// The service's current load; the GPU is unavailable once shut down.
    pub fn load(&self) -> Load {
        let mut gpu = self.state.gpu.load(Engine::Synthesis);
        gpu.available &= !*self.state.closed.borrow();
        Load {
            replies: MAX_REPLY_JOBS - self.state.replies.available_permits(),
            articles: MAX_ARTICLE_JOBS - self.state.articles.available_permits(),
            gpu,
        }
    }

    /// Holds off new requests while none are running, so the adapter may unload.
    pub(crate) fn reserve_idle(&self) -> Option<OwnedRwLockWriteGuard<()>> {
        let guard = self.state.admission.clone().try_write_owned().ok()?;
        let load = self.load();
        (load.replies == 0 && load.articles == 0 && !*self.state.closed.borrow()).then_some(guard)
    }

    /// Closes the service: running requests fail with [`Error::Closed`] and the adapter is dropped.
    pub fn shutdown(&self) {
        self.state.close();
    }

    /// Checks `request` against the service's and the adapter's rules.
    pub fn validate(&self, request: &Request) -> Result<()> {
        let adapter = self.adapter().ok_or(Error::Closed)?;
        validation::validate_request(&self.state.capabilities, request)?;
        adapter.validate(request)
    }

    /// Starts a streaming synthesis: write text into the input, read events from the output.
    ///
    /// Fails with [`Error::Busy`] when the request's usage is at capacity.
    pub fn open(&self, request: Request) -> Result<(TextInput, Synthesis)> {
        self.open_shared(Arc::new(request), pipeline::Direct)
    }

    fn open_shared(
        &self,
        request: Arc<Request>,
        renderer: impl pipeline::Renderer<A>,
    ) -> Result<(TextInput, Synthesis)> {
        let runtime = tokio::runtime::Handle::try_current()
            .map_err(|_| Error::Invalid("synthesis needs a Tokio runtime"))?;
        self.validate(&request)?;
        let admission = self
            .state
            .admission
            .clone()
            .try_read_owned()
            .map_err(|_| Error::Busy)?;
        let limit = match request.usage {
            Usage::Reply => &self.state.replies,
            Usage::Article => &self.state.articles,
        };
        let permit = Arc::clone(limit)
            .try_acquire_owned()
            .map_err(|err| match err {
                TryAcquireError::NoPermits => Error::Busy,
                TryAcquireError::Closed => Error::Closed,
            })?;
        let (text, packets) = mpsc::channel(INPUT_PACKETS);
        let (output, events) = mpsc::channel(OUTPUT_PACKETS);
        let mut closed = self.state.closed.subscribe();
        let state = Arc::clone(&self.state);
        let worker = runtime.spawn(async move {
            let _admission = admission;
            tokio::select! {
                biased;
                result = pipeline::synthesize(pipeline::Pipeline {state, slot: Arc::new(permit), request}, packets, output, renderer) => result,
                _ = closed.wait_for(|closed| *closed) => Err(Error::Closed),
            }
        }.in_current_span());
        Ok((
            TextInput::new(text, worker.abort_handle()),
            Synthesis::new(events, worker),
        ))
    }

    /// Renders up to 1 MiB directly. Interruptions propagate without replay.
    pub fn synthesize_text(&self, request: Request, text: String) -> Result<Synthesis> {
        self.inline(Arc::new(request), text, pipeline::Direct)
    }

    /// Renders a WebSocket narration chunk without replay, even though narration
    /// shares article capacity. Converse and RTC also use direct rendering.
    pub fn synthesize_narration(&self, request: Arc<Request>, text: String) -> Result<Synthesis> {
        self.inline(request, text, pipeline::Direct)
    }

    fn inline(
        &self,
        request: Arc<Request>,
        text: String,
        renderer: impl pipeline::Renderer<A>,
    ) -> Result<Synthesis> {
        if text.len() > MAX_INLINE_BYTES || !text.graphemes(true).all(valid_input) {
            return Err(Error::Invalid(
                "invalid or oversized inline text; use streaming for long inputs",
            ));
        }
        let (input, mut output) = self.open_shared(request, renderer)?;
        output.feed(input, text);
        Ok(output)
    }
}

impl Tts<Kokoro> {
    /// Recovers each unpublished HTTP or gRPC article piece once after worker
    /// interruption. WebSocket narration and interactive replies never replay.
    pub fn synthesize_article(&self, request: Request, text: String) -> Result<Synthesis> {
        if request.usage != Usage::Article {
            return Err(Error::Invalid("article synthesis requires article usage"));
        }
        let ready = self.adapter().ok_or(Error::Closed)?.readiness();
        self.inline(Arc::new(request), text, pipeline::Article(ready))
    }
}
