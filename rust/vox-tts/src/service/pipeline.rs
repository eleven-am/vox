//! One synthesis worker: buffering text into speakable spans, preparing and
//! rendering each span on the GPU queue, and publishing its audio.

use std::{future::Future, sync::Arc};

use tokio::sync::{mpsc, OwnedSemaphorePermit};
use vox_runtime::{
    cuda::{
        recovery::{Attempt, Readiness},
        MAX_SYNTHESIS_SECONDS,
    },
    Class, Engine, Outcome,
};

use super::{stream::Packet, State};
use crate::{text::TextBuffer, Error, Event, Kokoro, Pcm, Request, Result, Synthesizer, Usage};

const OUTPUT_BLOCK_SAMPLES: usize = 2048;

pub(super) struct Pipeline<A> {
    pub(super) state: Arc<State<A>>,
    pub(super) slot: Arc<OwnedSemaphorePermit>,
    pub(super) request: Arc<Request>,
}

/// Renders the text arriving on `packets` and publishes events to `output`.
///
/// Fails with [`Error::Invalid`] when the text overflows its buffer or holds
/// nothing speakable, and with [`Error::Cancelled`] when either side closes.
pub(super) async fn synthesize<A: Synthesizer>(
    pipeline: Pipeline<A>,
    mut packets: mpsc::Receiver<Packet>,
    output: mpsc::Sender<Event>,
    renderer: impl Renderer<A>,
) -> Result<()> {
    let Pipeline {
        state,
        slot,
        request,
    } = pipeline;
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
                let job = PieceJob {
                    state: &state,
                    slot: &slot,
                    class,
                    units,
                };
                let pcm = renderer.render(job, piece).await?;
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

pub(super) struct PieceJob<'a, A> {
    state: &'a Arc<State<A>>,
    slot: &'a Arc<OwnedSemaphorePermit>,
    class: Class,
    units: usize,
}

pub(super) trait Renderer<A: Synthesizer>: Send + Sync + 'static {
    fn render(
        &self,
        job: PieceJob<'_, A>,
        piece: A::Prepared,
    ) -> impl Future<Output = Result<Pcm>> + Send;
}

pub(super) struct Direct;

impl<A: Synthesizer> Renderer<A> for Direct {
    async fn render(&self, job: PieceJob<'_, A>, piece: A::Prepared) -> Result<Pcm> {
        job.run(move |adapter| async move { adapter.synthesize(piece).await })
            .await
    }
}

pub(super) struct Article(pub(super) Readiness);

impl Renderer<Kokoro> for Article {
    /// Waits outside the GPU lane. Only a complete, validated piece reaches publication.
    async fn render(
        &self,
        job: PieceJob<'_, Kokoro>,
        piece: <Kokoro as Synthesizer>::Prepared,
    ) -> Result<Pcm> {
        self.0
            .clone()
            .retry_once(
                piece,
                |input, attempt| {
                    let job = &job;
                    async move {
                        let pcm = job
                            .run(move |adapter| async move {
                                adapter.render_piece(input, attempt).await
                            })
                            .await?;
                        if attempt == Attempt::Replay {
                            tracing::info!(
                                "Recovered an interrupted article piece after worker restart"
                            );
                        }
                        Ok(pcm)
                    }
                },
                |error| matches!(error, Error::WorkerInterrupted(_)),
            )
            .await
    }
}

impl<A: Synthesizer> PieceJob<'_, A> {
    async fn run<F>(&self, render: impl FnOnce(Arc<A>) -> F + Send + 'static) -> Result<Pcm>
    where
        F: Future<Output = Result<Pcm>> + Send + 'static,
    {
        let Self {
            state,
            slot,
            class,
            units,
        } = *self;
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
                let result = render(adapter)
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
