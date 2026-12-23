use std::sync::Arc;

use tokio::{
    sync::{mpsc, watch, OwnedSemaphorePermit, Semaphore, TryAcquireError},
    task::{AbortHandle, JoinHandle},
};
use unicode_segmentation::UnicodeSegmentation;
use vox_runtime::cuda::MAX_SYNTHESIS_SECONDS;
use vox_runtime::{Class, Engine, Gpu, Outcome, QueueLoad};

use crate::{
    text::{valid_input, TextBuffer, MAX_INPUT_BYTES},
    Capabilities, Error, Event, Pcm, Request, Result, Synthesizer, Usage, Voice,
};

const INPUT_PACKETS: usize = 4;
const OUTPUT_PACKETS: usize = 4;
const OUTPUT_BLOCK_SAMPLES: usize = 2048;
const MAX_REPLY_JOBS: usize = 8;
const MAX_ARTICLE_JOBS: usize = 2;
const MAX_INLINE_BYTES: usize = 1024 * 1024;

#[derive(Clone, Copy, Debug)]
pub struct Load {
    pub replies: usize,
    pub articles: usize,
    pub gpu: QueueLoad,
}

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
    admission: Arc<tokio::sync::RwLock<()>>,
}

impl<A> State<A> {
    fn close(&self) {
        self.closed.send_replace(true);
        self.adapter.lock().unwrap().take();
    }
}

impl<A: Synthesizer> Tts<A> {
    pub(crate) fn adapter(&self) -> Option<Arc<A>> {
        self.state.adapter.lock().unwrap().clone()
    }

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
                admission: Arc::new(tokio::sync::RwLock::new(())),
            }),
        })
    }

    pub fn capabilities(&self) -> &Capabilities {
        &self.state.capabilities
    }

    pub fn load(&self) -> Load {
        let mut gpu = self.state.gpu.load(Engine::Synthesis);
        gpu.available &= !*self.state.closed.borrow();
        Load {
            replies: MAX_REPLY_JOBS - self.state.replies.available_permits(),
            articles: MAX_ARTICLE_JOBS - self.state.articles.available_permits(),
            gpu,
        }
    }

    pub(crate) fn reserve_idle(&self) -> Option<tokio::sync::OwnedRwLockWriteGuard<()>> {
        let guard = self.state.admission.clone().try_write_owned().ok()?;
        let load = self.load();
        (load.replies == 0 && load.articles == 0 && !*self.state.closed.borrow()).then_some(guard)
    }

    pub fn shutdown(&self) {
        self.state.close();
    }

    pub fn validate(&self, request: &Request) -> Result<()> {
        let adapter = self.adapter().ok_or(Error::Closed)?;
        validate_request(&self.state.capabilities, request)?;
        adapter.validate(request)
    }

    pub fn open(&self, request: Request) -> Result<(TextInput, Synthesis)> {
        self.open_shared(Arc::new(request))
    }

    fn open_shared(&self, request: Arc<Request>) -> Result<(TextInput, Synthesis)> {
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
                result = synthesize(state, Arc::new(permit), request, packets, output) => result,
                _ = closed.wait_for(|closed| *closed) => Err(Error::Closed),
            }
        });
        let abort = Some(worker.abort_handle());
        Ok((
            TextInput { text, abort },
            Synthesis {
                events,
                worker: Some(worker),
                feeder: None,
            },
        ))
    }

    pub fn from_text(&self, request: Request, text: String) -> Result<Synthesis> {
        self.from_shared_text(Arc::new(request), text)
    }

    pub fn from_shared_text(&self, request: Arc<Request>, text: String) -> Result<Synthesis> {
        if text.len() > MAX_INLINE_BYTES || !text.graphemes(true).all(valid_input) {
            return Err(Error::Invalid(
                "invalid or oversized inline text; use streaming for long inputs",
            ));
        }
        let (input, mut output) = self.open_shared(request)?;
        output.feeder = Some(tokio::spawn(send_text(input, text)));
        Ok(output)
    }
}

async fn send_text(mut input: TextInput, text: String) {
    let mut start = 0;
    for (index, grapheme) in text.grapheme_indices(true) {
        if index + grapheme.len() - start > MAX_INPUT_BYTES {
            if input.send(&text[start..index]).await.is_err() {
                input.abort = None;
                return;
            }
            start = index;
        }
    }
    if input.send(&text[start..]).await.is_err() {
        input.abort = None;
        return;
    }
    let _ = input.finish().await;
}

enum Packet {
    Text(String),
    Boundary,
    End,
}

pub struct TextInput {
    text: mpsc::Sender<Packet>,
    abort: Option<AbortHandle>,
}

impl TextInput {
    pub async fn send(&mut self, text: &str) -> Result<()> {
        if !valid_input(text) {
            return Err(Error::Invalid("invalid or oversized text packet"));
        }
        if !text.is_empty() {
            let slot = self.text.reserve().await.map_err(|_| Error::Closed)?;
            slot.send(Packet::Text(text.into()));
        }
        Ok(())
    }

    pub async fn finish(mut self) -> Result<()> {
        let result = self.text.send(Packet::End).await.map_err(|_| Error::Closed);
        self.abort = None;
        result
    }

    pub async fn flush_boundary(&mut self) -> Result<()> {
        self.text
            .send(Packet::Boundary)
            .await
            .map_err(|_| Error::Closed)
    }
}

impl Drop for TextInput {
    fn drop(&mut self) {
        if let Some(abort) = self.abort.take() {
            abort.abort();
        }
    }
}

pub struct Synthesis {
    events: mpsc::Receiver<Event>,
    worker: Option<JoinHandle<Result<()>>>,
    feeder: Option<JoinHandle<()>>,
}

impl Synthesis {
    pub async fn next_event(&mut self) -> Result<Option<Event>> {
        if let Some(event) = self.events.recv().await {
            return Ok(Some(event));
        }
        let worker = self.worker.as_mut().ok_or(Error::Closed)?;
        let result = worker.await;
        self.worker = None;
        match result {
            Ok(result) => result.map(|()| None),
            Err(error) if error.is_cancelled() => Err(Error::Cancelled),
            Err(error) => Err(Error::Model(format!("synthesis task failed: {error}"))),
        }
    }
}

impl Drop for Synthesis {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            worker.abort();
        }
        if let Some(feeder) = self.feeder.take() {
            feeder.abort();
        }
    }
}

fn validate_request(capabilities: &Capabilities, request: &Request) -> Result<()> {
    if !(0.5..=2.0).contains(&request.speed) {
        return Err(Error::Invalid("speed must be between 0.5 and 2.0"));
    }
    if request
        .language
        .as_ref()
        .is_some_and(|language| language.len() > 32)
    {
        return Err(Error::Invalid("language tag exceeds 32 bytes"));
    }
    match &request.voice {
        Voice::Default if capabilities.default_voice.is_none() => {
            Err(Error::Unsupported("this model has no default voice"))
        }
        Voice::Preset(id) if !capabilities.presets.iter().any(|voice| voice.id == *id) => {
            Err(Error::Unsupported("unknown preset voice"))
        }
        Voice::Reference(_) if !capabilities.reference_voice => {
            Err(Error::Unsupported("this model does not clone voices"))
        }
        Voice::Reference(reference) => validate_reference(reference),
        _ => Ok(()),
    }
}

fn validate_reference(reference: &crate::ReferenceVoice) -> Result<()> {
    if !(8_000..=48_000).contains(&reference.sample_rate)
        || reference.samples.is_empty()
        || reference.samples.len() > reference.sample_rate as usize * 30
        || reference
            .samples
            .iter()
            .any(|sample| !sample.is_finite() || sample.abs() > 1.0)
        || reference
            .transcript
            .as_ref()
            .is_some_and(|text| !valid_input(text))
    {
        return Err(Error::Invalid("invalid reference voice"));
    }
    Ok(())
}

async fn synthesize<A: Synthesizer>(
    state: Arc<State<A>>,
    slot: Arc<OwnedSemaphorePermit>,
    request: Arc<Request>,
    mut packets: mpsc::Receiver<Packet>,
    output: mpsc::Sender<Event>,
) -> Result<()> {
    let mut buffer = TextBuffer::default();
    let reply = request.usage == Usage::Reply;
    let mut produced = 0;
    while let Some(packet) = packets.recv().await {
        let (boundary, end) = match packet {
            Packet::Text(text) if buffer.push(&text) => (false, false),
            Packet::Text(_) => return Err(Error::Invalid("text buffer exceeded its byte limit")),
            Packet::Boundary => (true, false),
            Packet::End => (true, true),
        };
        while let Some(text) = buffer.next(boundary, reply && produced == 0) {
            let units = text.len();
            let pieces = prepare_chunk(&state, &slot, &request, text.clone()).await?;
            if pieces.is_empty() {
                continue;
            }
            if reply {
                output
                    .send(Event::SpanStarted { text })
                    .await
                    .map_err(|_| Error::Cancelled)?;
            }
            let mut pieces = pieces.into_iter().peekable();
            while let Some(piece) = pieces.next() {
                let class = if reply && produced == 0 {
                    Class::ReplyOpening
                } else {
                    Class::Background
                };
                let pcm = synthesize_chunk(&state, &slot, class, units, piece).await?;
                if reply && pieces.peek().is_none() {
                    output
                        .send(Event::SpanSized {
                            through_sample: produced + pcm.samples.len() as u64,
                        })
                        .await
                        .map_err(|_| Error::Cancelled)?;
                }
                produced += publish_audio(&output, pcm, state.capabilities.sample_rate).await?;
            }
        }
        if end {
            if produced == 0 {
                return Err(Error::Invalid("no speakable text"));
            }
            return output
                .send(Event::Completed { samples: produced })
                .await
                .map_err(|_| Error::Cancelled);
        }
    }
    Err(Error::Cancelled)
}

async fn prepare_chunk<A: Synthesizer>(
    state: &Arc<State<A>>,
    slot: &Arc<OwnedSemaphorePermit>,
    request: &Arc<Request>,
    text: String,
) -> Result<Vec<A::Prepared>> {
    let adapter = state.adapter.lock().unwrap().clone().ok_or(Error::Closed)?;
    let request = Arc::clone(request);
    let slot = Arc::clone(slot);
    let result = tokio::spawn(async move {
        let _slot = slot;
        adapter.prepare(text, request).await
    })
    .await
    .map_err(|error| Error::Model(format!("text preparation failed: {error}")))?;
    if matches!(&result, Err(Error::WorkerUnavailable(_))) {
        state.close();
    }
    result
}

async fn synthesize_chunk<A: Synthesizer>(
    state: &Arc<State<A>>,
    slot: &Arc<OwnedSemaphorePermit>,
    class: Class,
    units: usize,
    prepared: A::Prepared,
) -> Result<Pcm> {
    let weak = Arc::downgrade(state);
    let slot = Arc::clone(slot);
    state
        .gpu
        .run_with_outcome(Engine::Synthesis, class, units, async move {
            let _slot = slot;
            let Some(state) = weak.upgrade() else {
                return Outcome::success(Err(Error::Closed));
            };
            let adapter = state.adapter.lock().unwrap().clone();
            let Some(adapter) = adapter else {
                return Outcome::success(Err(Error::Closed));
            };
            let result = adapter
                .synthesize(prepared)
                .await
                .and_then(|pcm| validate_pcm(pcm, state.capabilities.sample_rate));
            if matches!(&result, Err(Error::Model(_))) {
                Outcome::then(result, move || state.close())
            } else {
                Outcome::success(result)
            }
        })
        .await?
}

async fn publish_audio(output: &mpsc::Sender<Event>, pcm: Pcm, rate: u32) -> Result<u64> {
    let samples = pcm.samples.len() as u64;
    for block in pcm.samples.chunks(OUTPUT_BLOCK_SAMPLES) {
        output
            .send(Event::Audio(Pcm {
                samples: block.to_vec(),
                sample_rate: rate,
            }))
            .await
            .map_err(|_| Error::Cancelled)?;
    }
    Ok(samples)
}

fn validate_pcm(pcm: Pcm, rate: u32) -> Result<Pcm> {
    if pcm.sample_rate != rate
        || pcm.samples.is_empty()
        || pcm.samples.len() > (rate * MAX_SYNTHESIS_SECONDS) as usize
        || pcm
            .samples
            .iter()
            .any(|sample| !sample.is_finite() || sample.abs() > 1.0)
    {
        return Err(Error::Model("adapter returned invalid PCM".into()));
    }
    Ok(pcm)
}
