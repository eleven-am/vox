mod context_audio;
mod silence;

use std::{collections::VecDeque, future::Future, path::Path, pin::Pin};

use sherpa_onnx::{LinearResampler, SileroVadModelConfig, VadModelConfig, VoiceActivityDetector};
use tokio::{
    runtime::Handle,
    sync::{mpsc, watch},
    task::{AbortHandle, JoinHandle},
};

use crate::stitch::{Stitcher, Window, OVERLAP_SAMPLES};
use crate::{parakeet::Recognition, scheduler::Admission, Error, Result, TranscriptSegment};
use crate::{
    turn_endpoint::{score_audio_span, PauseHistory, TurnEndpoint},
    SmartTurn, MAX_WINDOW_SAMPLES, SAMPLE_RATE,
};
use vox_runtime::cuda::checked_asset;

use self::silence::{DecodeAudio, SpeechGaps};
pub use context_audio::TurnAudio;

#[cfg(feature = "turn-replay")]
use crate::turn_replay::{Observation, PauseTrace, Trace};

const VAD_FRAME: usize = 512;
const VAD_CONTEXT_SAMPLES: usize = 64;
const INPUT_FRAMES: usize = 4;
const OUTPUT_SEGMENTS: usize = 4;
const MAX_PACKET_MS: usize = 200;
const VAD_PAUSE_MS: u64 = 400;
const VAD_PAUSE_SAMPLES: u64 = SAMPLE_RATE as u64 * VAD_PAUSE_MS / 1_000;
const TURN_SILENCE_SAMPLES: u64 = SAMPLE_RATE as u64 * crate::DEFAULT_LIVE_SILENCE_MS as u64 / 1000;
const MIN_SPEECH_SECONDS: f32 = 0.096;
const EVIDENCE_SPEECH_SAMPLES: u64 = SAMPLE_RATE as u64 / 2;
const EVIDENCE_RETRY_SAMPLES: u64 = SAMPLE_RATE as u64 * 85 / 100;
const ONSET_LOOKAHEAD_SAMPLES: u64 = 5 * VAD_FRAME as u64;
const MAX_SMART_PAUSE_SPAN: u64 = VAD_PAUSE_SAMPLES + ONSET_LOOKAHEAD_SAMPLES;
const VAD_LOOKBACK: usize = 4 * VAD_FRAME + (SAMPLE_RATE as f32 * MIN_SPEECH_SECONDS) as usize;
const MAX_ACTIVE_SAMPLES: usize = MAX_WINDOW_SAMPLES - VAD_LOOKBACK - OVERLAP_SAMPLES;
const MAX_TURN_TAIL: u64 =
    (MAX_WINDOW_SAMPLES - VAD_LOOKBACK) as u64 - TURN_SILENCE_SAMPLES - ONSET_LOOKAHEAD_SAMPLES;
const MAX_SMART_TURN_TAIL: u64 = (MAX_WINDOW_SAMPLES - VAD_LOOKBACK) as u64 - MAX_SMART_PAUSE_SPAN;
const LIVE_AUDIO_CAPACITY: usize = MAX_WINDOW_SAMPLES + VAD_LOOKBACK;
const SILERO_SHA256: &str = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3";

#[derive(Clone, Copy, Debug)]
pub struct LiveFormat {
    pub sample_rate: u32,
    pub channels: u8,
}

pub struct LiveSession {
    pub input: LiveInput,
    pub output: LiveOutput,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EvidenceRequest {
    pub speech_start: u64,
    pub candidate_id: u64,
}

#[derive(Clone)]
pub struct EvidenceControl(watch::Sender<Option<EvidenceRequest>>);

impl EvidenceControl {
    pub fn request(&self, request: Option<EvidenceRequest>) {
        self.0.send_replace(request);
    }

    pub fn accepts(&self, request: EvidenceRequest) -> bool {
        *self.0.borrow() == Some(request)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum LiveEvent {
    Transcript(TranscriptSegment),
    TurnPreview {
        id: u64,
        segment: TranscriptSegment,
    },
    UtteranceCompleted {
        end_sample: u64,
    },
    ContextAudio(TurnAudio),
    UtteranceInterrupted,
    SpeechStarted {
        sample: u64,
    },
    SpeechStopped {
        sample: u64,
    },
    EndpointScored {
        probability: f32,
        end_sample: u64,
        complete: bool,
    },
    InterruptionEvidence {
        request: EvidenceRequest,
        source: EvidenceSource,
        text: String,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EvidenceSource {
    OpeningWindow,
    RetryWindow,
    PausedSpeech,
}

#[derive(Default)]
struct LiveMode {
    endpoint: Option<TurnEndpoint>,
    conversation_events: bool,
    turn_previews: bool,
    capture_context: bool,
    #[cfg(feature = "turn-replay")]
    collect: bool,
    #[cfg(feature = "turn-replay")]
    trace: Option<Trace>,
}

impl LiveMode {
    fn collecting(&self) -> bool {
        #[cfg(feature = "turn-replay")]
        {
            self.collect
        }
        #[cfg(not(feature = "turn-replay"))]
        {
            false
        }
    }

    fn detect_boundaries(&self) -> bool {
        #[cfg(feature = "turn-replay")]
        if self.trace.is_some() {
            return true;
        }
        self.conversation_events
    }
}

#[cfg(feature = "turn-replay")]
pub fn collect_turn_audio(
    silero_path: &Path,
    model: SmartTurn,
    samples: &[i16],
) -> Result<Observation> {
    if Handle::try_current().is_ok() {
        return Err(Error::Configuration(
            "synchronous replay must run outside Tokio",
        ));
    }
    let trace = Trace::new();
    let silero = Silero::load(silero_path)?;
    let mut segmenter = silero.segmenter()?;
    segmenter.mode = LiveMode {
        endpoint: Some(TurnEndpoint::for_collection(model)),
        collect: true,
        trace: Some(trace.clone()),
        ..LiveMode::default()
    };
    let mut audio = LiveAudio::new(LiveFormat {
        sample_rate: SAMPLE_RATE,
        channels: 1,
    })?;
    for frame in samples.chunks(VAD_FRAME) {
        segmenter.accept(audio.normalize(frame, false), false)?;
    }
    segmenter.accept(audio.normalize(&[], true), true)?;
    trace.finish()
}

impl LiveSession {
    pub(crate) fn new(admission: Admission, silero: &Silero, format: LiveFormat) -> Result<Self> {
        Self::start(admission, silero, format, LiveMode::default())
    }

    pub(crate) fn streaming(
        admission: Admission,
        silero: &Silero,
        format: LiveFormat,
    ) -> Result<Self> {
        Self::start(
            admission,
            silero,
            format,
            LiveMode {
                conversation_events: true,
                ..LiveMode::default()
            },
        )
    }

    pub(crate) fn conversation(
        admission: Admission,
        silero: &Silero,
        format: LiveFormat,
        model: SmartTurn,
        turn_previews: bool,
        capture_context: bool,
    ) -> Result<Self> {
        Self::start(
            admission,
            silero,
            format,
            LiveMode {
                endpoint: Some(TurnEndpoint::new(model)),
                conversation_events: true,
                turn_previews,
                capture_context,
                ..LiveMode::default()
            },
        )
    }

    #[cfg(feature = "turn-replay")]
    pub(crate) fn with_replay(
        admission: Admission,
        silero: &Silero,
        format: LiveFormat,
        model: SmartTurn,
        trace: Trace,
        collect: bool,
    ) -> Result<Self> {
        Self::start(
            admission,
            silero,
            format,
            LiveMode {
                endpoint: Some(TurnEndpoint::new(model)),
                trace: Some(trace),
                collect,
                turn_previews: true,
                ..LiveMode::default()
            },
        )
    }

    fn start(
        admission: Admission,
        silero: &Silero,
        format: LiveFormat,
        mode: LiveMode,
    ) -> Result<Self> {
        let runtime = Handle::try_current()
            .map_err(|_| Error::Configuration("live STT needs a Tokio runtime"))?;
        let audio = LiveAudio::new(format)?;
        let (samples, frames) = mpsc::channel(INPUT_FRAMES);
        let (transcripts, segments) = mpsc::channel(OUTPUT_SEGMENTS);
        let (evidence, evidence_requests) = watch::channel(None);
        let silero = silero.clone();
        let worker = runtime.spawn(run(
            admission,
            audio,
            silero,
            frames,
            transcripts,
            mode,
            evidence_requests,
        ));
        Ok(Self {
            input: LiveInput {
                samples,
                abort: Some(worker.abort_handle()),
                format,
                evidence,
            },
            output: LiveOutput {
                segments,
                worker: Some(worker),
            },
        })
    }
}

enum Input {
    Pcm(Vec<i16>),
    End,
}

pub struct LiveInput {
    samples: mpsc::Sender<Input>,
    abort: Option<AbortHandle>,
    format: LiveFormat,
    evidence: watch::Sender<Option<EvidenceRequest>>,
}

impl LiveInput {
    pub fn evidence_control(&self) -> EvidenceControl {
        EvidenceControl(self.evidence.clone())
    }

    pub async fn send_pcm16(&mut self, interleaved: &[i16]) -> Result<()> {
        let channels = self.format.channels as usize;
        if interleaved.is_empty()
            || interleaved.len() % channels != 0
            || interleaved.len() / channels
                > self.format.sample_rate as usize * MAX_PACKET_MS / 1000
        {
            return Err(Error::InvalidAudio(
                "expected complete PCM frames, at most 200 ms per packet",
            ));
        }
        let slot = self.samples.reserve().await.map_err(|_| Error::Closed)?;
        slot.send(Input::Pcm(interleaved.to_vec()));
        Ok(())
    }

    pub async fn finish(mut self) -> Result<()> {
        self.samples
            .send(Input::End)
            .await
            .map_err(|_| Error::Closed)?;
        self.abort = None;
        Ok(())
    }
}

impl Drop for LiveInput {
    fn drop(&mut self) {
        if let Some(abort) = self.abort.take() {
            abort.abort();
        }
    }
}

pub struct LiveOutput {
    segments: mpsc::Receiver<LiveEvent>,
    worker: Option<JoinHandle<Result<()>>>,
}

impl LiveOutput {
    pub async fn next_event(&mut self) -> Result<Option<LiveEvent>> {
        if let Some(segment) = self.segments.recv().await {
            return Ok(Some(segment));
        }
        let Some(worker) = &mut self.worker else {
            return Err(Error::Closed);
        };
        let outcome = worker.await;
        self.worker = None;
        match outcome {
            Ok(result) => result.map(|()| None),
            Err(error) if error.is_cancelled() => Err(Error::Cancelled),
            Err(error) => Err(Error::Model(format!("live STT worker failed: {error}"))),
        }
    }
}

impl Drop for LiveOutput {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            worker.abort();
        }
    }
}

async fn run(
    admission: Admission,
    audio: LiveAudio,
    silero: Silero,
    frames: mpsc::Receiver<Input>,
    transcripts: mpsc::Sender<LiveEvent>,
    mode: LiveMode,
    evidence: watch::Receiver<Option<EvidenceRequest>>,
) -> Result<()> {
    let mut closed = admission.closed();
    tokio::select! {
        biased;
        result = run_live(
            admission,
            audio,
            silero,
            frames,
            transcripts,
            mode,
            evidence,
        ) => result,
        _ = closed.wait_for(|closed| *closed) => Err(Error::Closed),
    }
}

async fn run_live(
    admission: Admission,
    audio: LiveAudio,
    silero: Silero,
    mut frames: mpsc::Receiver<Input>,
    transcripts: mpsc::Sender<LiveEvent>,
    mode: LiveMode,
    mut evidence: watch::Receiver<Option<EvidenceRequest>>,
) -> Result<()> {
    let slot = admission.hold_slot();
    let mut processor = tokio::task::spawn_blocking(move || {
        let _slot = slot;
        let segmenter = silero.segmenter()?;
        let segmenter = Segmenter { mode, ..segmenter };
        Ok::<_, Error>(LiveProcessor { audio, segmenter })
    })
    .await
    .map_err(live_cpu_error)??;
    let cpu_slot = admission.hold_slot();
    let mut decoder = LiveDecoder::new(admission);
    let mut turn = LiveTurn::default();
    #[cfg(feature = "turn-replay")]
    {
        turn.trace = processor.segmenter.mode.trace.clone();
    }
    loop {
        let frame = tokio::select! {
            biased;
            Ok(()) = evidence.changed() => {
                let active = *evidence.borrow();
                decoder.discard_revoked_evidence(active);
                turn.start_candidate(&mut decoder);
                continue;
            }
            result = decoder.completed() => {
                let result = match result {
                    Err(Error::WorkerInterrupted(_)) => {
                        turn.discard_interrupted(&mut processor.segmenter, &transcripts).await?;
                        continue;
                    }
                    result => result?,
                };
                if let Some(mut decoded) = result {
                    let active = *evidence.borrow();
                    if let Some(event) = decoded.take_interruption_evidence(active) {
                        emit(&transcripts, event).await?;
                    }
                    if let Decoded::Final(window) = decoded {
                        turn.accept_decode(window);
                    }
                }
                turn.start_candidate(&mut decoder);
                continue;
            }
            frame = frames.recv() => frame.ok_or(Error::Cancelled)?,
        };
        let end = matches!(frame, Input::End);
        let request = if decoder.is_running() {
            None
        } else {
            *evidence.borrow()
        };
        let slot = cpu_slot.clone();
        let mut processed = tokio::task::spawn_blocking(move || {
            let _slot = slot;
            processor.accept(frame, request)
        })
        .await
        .map_err(live_cpu_error)??;
        processor = processed.processor;
        let backlog_drained = !end && frames.is_empty();
        processor.segmenter.release_after_packet(
            backlog_drained,
            turn.recognized_pause(),
            &mut processed.events,
        )?;
        let preview_eligible = backlog_drained && stays_open_for_preview(&processed.events);
        for event in processed.events {
            let result = match event {
                SegmenterEvent::Candidate(window) => {
                    turn.set_candidate(window, &mut decoder);
                    Ok(())
                }
                SegmenterEvent::Resumed => {
                    turn.resume(&mut decoder);
                    Ok(())
                }
                SegmenterEvent::Rollover(window) => {
                    turn.rollover(window, &mut decoder, &transcripts).await
                }
                SegmenterEvent::RetainPaused => {
                    turn.retain_paused(&mut decoder, &transcripts).await
                }
                SegmenterEvent::Ended => turn.finish(&mut decoder, &transcripts).await,
                SegmenterEvent::Committed => turn.commit_ready(&mut decoder, &transcripts).await,
                SegmenterEvent::Notify(event) => emit(&transcripts, event).await,
            };
            if matches!(&result, Err(Error::WorkerInterrupted(_))) {
                turn.discard_interrupted(&mut processor.segmenter, &transcripts)
                    .await?;
                break;
            }
            result?;
        }
        if preview_eligible && frames.is_empty() {
            turn.preview_open_pause(&processor.segmenter, &transcripts);
        }
        if end {
            return Ok(());
        }
        turn.start_candidate(&mut decoder);
        if let Some((scan, samples)) = processed
            .evidence
            .filter(|(scan, _)| !decoder.is_running() && *evidence.borrow() == Some(scan.request))
        {
            processor.segmenter.evidence.record(scan);
            decoder.start_evidence(scan, samples);
        }
    }
}

fn stays_open_for_preview(events: &[SegmenterEvent]) -> bool {
    !events.iter().any(|event| {
        matches!(
            event,
            SegmenterEvent::Committed
                | SegmenterEvent::Ended
                | SegmenterEvent::Resumed
                | SegmenterEvent::Rollover(_)
                | SegmenterEvent::RetainPaused
        )
    })
}

fn live_cpu_error(error: tokio::task::JoinError) -> Error {
    Error::Model(format!("live audio processing failed: {error}"))
}

struct LiveProcessor {
    audio: LiveAudio,
    segmenter: Segmenter,
}

struct ProcessedInput {
    processor: LiveProcessor,
    events: Vec<SegmenterEvent>,
    evidence: Option<(EvidenceScan, Vec<f32>)>,
}

impl LiveProcessor {
    fn accept(mut self, packet: Input, request: Option<EvidenceRequest>) -> Result<ProcessedInput> {
        let (samples, end) = match packet {
            Input::Pcm(pcm) => (self.audio.normalize(&pcm, false), false),
            Input::End => (self.audio.normalize(&[], true), true),
        };
        let events = self.segmenter.accept(samples, end)?;
        let evidence = request.and_then(|request| self.segmenter.evidence_audio(request));
        Ok(ProcessedInput {
            processor: self,
            events,
            evidence,
        })
    }
}

#[derive(Default)]
struct LiveTurn {
    candidate: Option<Candidate>,
    stitched: Option<StitchedTurn>,
    offered_preview: Option<PauseId>,
    #[cfg(feature = "turn-replay")]
    trace: Option<Trace>,
}

enum Candidate {
    Pending(AudioWindow),
    Recognized(RecognizedWindow),
}

enum Decoded {
    Final(RecognizedWindow),
    Evidence { scan: EvidenceScan, text: String },
}

impl Decoded {
    fn take_interruption_evidence(&mut self, active: Option<EvidenceRequest>) -> Option<LiveEvent> {
        let active = active?;
        let (source, text) = match self {
            Self::Evidence { scan, text } if scan.request == active => {
                (scan.attempt.source(), std::mem::take(text))
            }
            Self::Final(window) if window.matches_interruption(active) => (
                EvidenceSource::PausedSpeech,
                window.recognition.text.clone(),
            ),
            _ => return None,
        };
        Some(LiveEvent::InterruptionEvidence {
            request: active,
            source,
            text,
        })
    }
}

struct StitchedTurn {
    stitcher: Stitcher,
    end_sample: u64,
}

impl LiveTurn {
    async fn discard_interrupted(
        &mut self,
        segmenter: &mut Segmenter,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) -> Result<()> {
        self.candidate = None;
        self.stitched = None;
        self.offered_preview = None;
        segmenter.discard_utterance();
        emit(transcripts, LiveEvent::UtteranceInterrupted).await
    }
    fn recognized_pause(&self) -> Option<RecognizedPause> {
        if let Some(Candidate::Recognized(window)) = &self.candidate {
            return Some(RecognizedPause {
                pause: window.pause,
                end_sample: window.end_sample,
            });
        }
        self.stitched.as_ref().map(|stitched| RecognizedPause {
            pause: None,
            end_sample: stitched.end_sample,
        })
    }

    fn set_candidate(&mut self, window: AudioWindow, decoder: &mut LiveDecoder) {
        decoder.cancel_request();
        self.candidate = Some(Candidate::Pending(window));
    }

    fn start_candidate(&mut self, decoder: &mut LiveDecoder) {
        if decoder.is_running() {
            return;
        }
        if let Some(Candidate::Pending(window)) = self
            .candidate
            .take_if(|candidate| matches!(candidate, Candidate::Pending(_)))
        {
            decoder.start(window);
        }
    }

    fn accept_decode(&mut self, window: RecognizedWindow) {
        self.candidate = Some(Candidate::Recognized(window));
    }

    fn resume(&mut self, decoder: &mut LiveDecoder) {
        self.candidate = None;
        self.offered_preview = None;
        decoder.cancel_final_request();
    }

    fn preview_open_pause(&mut self, segmenter: &Segmenter, transcripts: &mpsc::Sender<LiveEvent>) {
        let Some(Candidate::Recognized(window)) = &self.candidate else {
            return;
        };
        if let Some(preview) = segmenter.preview(window) {
            self.offer_preview(preview, transcripts);
        }
    }

    fn offer_preview(&mut self, preview: PreviewDraft, transcripts: &mpsc::Sender<LiveEvent>) {
        let PreviewDraft { id, segment } = preview;
        if self.stitched.is_none()
            && self.offered_preview != Some(id)
            && transcripts
                .try_send(LiveEvent::TurnPreview { id: id.0, segment })
                .is_ok()
        {
            self.offered_preview = Some(id);
            #[cfg(feature = "turn-replay")]
            if let Some(trace) = &self.trace {
                trace.preview();
            }
        }
    }

    async fn rollover(
        &mut self,
        window: AudioWindow,
        decoder: &mut LiveDecoder,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) -> Result<()> {
        self.set_candidate(window, decoder);
        self.retain_paused(decoder, transcripts).await
    }

    async fn retain_paused(
        &mut self,
        decoder: &mut LiveDecoder,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) -> Result<()> {
        let recognized = self.take_recognized(decoder).await?.ok_or(Error::Closed)?;
        self.append_window(recognized, transcripts).await
    }

    async fn append_window(
        &mut self,
        window: RecognizedWindow,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) -> Result<()> {
        if self
            .stitched
            .as_ref()
            .is_some_and(|stitched| window.start_sample >= stitched.end_sample)
        {
            if let Some(segment) = self.stitched.take().and_then(|part| part.stitcher.finish()) {
                emit(transcripts, LiveEvent::Transcript(segment)).await?;
            }
        }
        let stitched = self.stitched.get_or_insert_with(|| StitchedTurn {
            stitcher: Stitcher::starting_at(window.start_sample),
            end_sample: window.end_sample,
        });
        stitched.end_sample = window.end_sample;
        if let Some(segment) = stitched.stitcher.push(Window::from_recognition(
            window.recognition,
            window.start_sample,
            window.end_sample,
        ))? {
            emit(transcripts, LiveEvent::Transcript(segment)).await?;
        }
        Ok(())
    }

    async fn finish(
        &mut self,
        decoder: &mut LiveDecoder,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) -> Result<()> {
        let recognized = self.take_recognized(decoder).await?;
        self.publish_final(recognized, transcripts).await
    }

    async fn commit_ready(
        &mut self,
        decoder: &mut LiveDecoder,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) -> Result<()> {
        let recognized = match self.candidate.take() {
            Some(Candidate::Recognized(window)) => Some(window),
            None if self.stitched.is_some() => None,
            _ => {
                return Err(Error::Model(
                    "endpoint released without a matching transcript".into(),
                ));
            }
        };
        decoder.cancel_request();
        self.publish_final(recognized, transcripts).await
    }

    async fn publish_final(
        &mut self,
        recognized: Option<RecognizedWindow>,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) -> Result<()> {
        if let Some(window) = recognized {
            if self.stitched.is_some() {
                self.append_window(window, transcripts).await?;
            } else {
                self.offered_preview = None;
                let RecognizedWindow {
                    recognition,
                    start_sample,
                    end_sample,
                    ..
                } = window;
                if !recognition.text.is_empty() {
                    emit(
                        transcripts,
                        LiveEvent::Transcript(TranscriptSegment {
                            text: recognition.text,
                            start_sample,
                            end_sample,
                        }),
                    )
                    .await?;
                }
                return emit(transcripts, LiveEvent::UtteranceCompleted { end_sample }).await;
            }
        }
        self.offered_preview = None;
        if let Some(stitched) = self.stitched.take() {
            if let Some(segment) = stitched.stitcher.finish() {
                emit(transcripts, LiveEvent::Transcript(segment)).await?;
            }
            emit(
                transcripts,
                LiveEvent::UtteranceCompleted {
                    end_sample: stitched.end_sample,
                },
            )
            .await?;
        }
        Ok(())
    }

    async fn take_recognized(
        &mut self,
        decoder: &mut LiveDecoder,
    ) -> Result<Option<RecognizedWindow>> {
        self.start_candidate(decoder);
        while decoder.is_running() {
            if let Some(Decoded::Final(window)) = decoder.completed().await? {
                self.accept_decode(window);
            }
            self.start_candidate(decoder);
        }
        match self.candidate.take() {
            Some(Candidate::Recognized(window)) => Ok(Some(window)),
            None => Ok(None),
            Some(Candidate::Pending(_)) => Err(Error::Closed),
        }
    }
}

type DecodeFuture = Pin<Box<dyn Future<Output = Result<Recognition>> + Send>>;

enum LiveDecoder {
    Idle(Admission),
    Running(InFlightDecode),
    Failed,
}

struct InFlightDecode {
    admission: Admission,
    purpose: DecodePurpose,
    work: DecodeFuture,
}

#[derive(Clone, Copy)]
enum DecodePurpose {
    Final(DecodeSpan),
    Evidence(EvidenceScan),
}

#[derive(Clone, Copy)]
struct DecodeSpan {
    start_sample: u64,
    end_sample: u64,
    pause: Option<PauseId>,
    speech_onset: Option<u64>,
}

struct RecognizedWindow {
    start_sample: u64,
    end_sample: u64,
    pause: Option<PauseId>,
    speech_onset: Option<u64>,
    recognition: Recognition,
}

impl RecognizedWindow {
    fn preview(&self) -> Option<PreviewDraft> {
        let pause = self.pause?;
        if self.recognition.text.trim().is_empty() {
            return None;
        }
        Some(PreviewDraft {
            id: pause,
            segment: TranscriptSegment {
                text: self.recognition.text.clone(),
                start_sample: self.start_sample,
                end_sample: self.end_sample,
            },
        })
    }

    fn matches_interruption(&self, request: EvidenceRequest) -> bool {
        self.speech_onset == Some(request.speech_start)
            && request.speech_start < self.end_sample
            && !self.recognition.text.trim().is_empty()
    }
}

impl LiveDecoder {
    fn new(admission: Admission) -> Self {
        Self::Idle(admission)
    }

    fn is_running(&self) -> bool {
        matches!(self, Self::Running(_))
    }

    fn start(&mut self, window: AudioWindow) {
        let purpose = DecodePurpose::Final(DecodeSpan {
            start_sample: window.start_sample,
            end_sample: window.end_sample,
            pause: window.pause,
            speech_onset: window.speech_onset,
        });
        self.dispatch(
            window.audio,
            purpose,
            #[cfg(feature = "turn-replay")]
            window.trace,
        );
    }

    fn start_evidence(&mut self, scan: EvidenceScan, audio: Vec<f32>) {
        self.dispatch(
            DecodeAudio::unchanged(audio),
            DecodePurpose::Evidence(scan),
            #[cfg(feature = "turn-replay")]
            None,
        );
    }

    fn dispatch(
        &mut self,
        audio: DecodeAudio,
        purpose: DecodePurpose,
        #[cfg(feature = "turn-replay")] trace: Option<PauseTrace>,
    ) {
        let Self::Idle(admission) = std::mem::replace(self, Self::Failed) else {
            unreachable!("a new decode requires an idle admission");
        };
        let mut job_admission = admission.clone();
        *self = Self::Running(InFlightDecode {
            admission,
            purpose,
            work: Box::pin(async move {
                let DecodeAudio { samples, offsets } = audio;
                match purpose {
                    DecodePurpose::Evidence(_) => job_admission.decode_evidence(samples).await,
                    DecodePurpose::Final(_) => {
                        let mut result = job_admission
                            .decode_live_final(
                                samples,
                                #[cfg(feature = "turn-replay")]
                                trace,
                            )
                            .await?;
                        offsets.restore(&mut result.offsets);
                        Ok(result)
                    }
                }
            }),
        });
    }

    fn cancel_final_request(&mut self) {
        if matches!(self, Self::Running(running) if matches!(running.purpose, DecodePurpose::Final(_)))
        {
            self.cancel_request();
        }
    }

    fn discard_revoked_evidence(&mut self, active: Option<EvidenceRequest>) {
        if matches!(self, Self::Running(running) if matches!(running.purpose,
            DecodePurpose::Evidence(scan) if active != Some(scan.request)))
        {
            self.cancel_request();
        }
    }

    fn cancel_request(&mut self) {
        if let Self::Running(running) = self {
            *self = Self::Idle(running.admission.clone());
        }
    }

    async fn completed(&mut self) -> Result<Option<Decoded>> {
        let running = match self {
            Self::Idle(_) => return std::future::pending().await,
            Self::Running(running) => running,
            Self::Failed => return Err(Error::Closed),
        };
        let result = running.work.as_mut().await;
        let admission = running.admission.clone();
        let purpose = running.purpose;
        let evidence_skipped = matches!(purpose, DecodePurpose::Evidence(_))
            && matches!(&result, Err(Error::Busy | Error::WorkerInterrupted(_)));
        *self = if result.is_ok()
            || evidence_skipped
            || matches!(&result, Err(Error::WorkerInterrupted(_)))
        {
            Self::Idle(admission)
        } else {
            Self::Failed
        };
        if evidence_skipped {
            return Ok(None);
        }
        let recognition = result?;
        Ok(Some(match purpose {
            DecodePurpose::Final(span) => Decoded::Final(RecognizedWindow {
                start_sample: span.start_sample,
                end_sample: span.end_sample,
                pause: span.pause,
                speech_onset: span.speech_onset,
                recognition,
            }),
            DecodePurpose::Evidence(scan) => Decoded::Evidence {
                scan,
                text: recognition.text,
            },
        }))
    }
}

async fn emit(transcripts: &mpsc::Sender<LiveEvent>, event: LiveEvent) -> Result<()> {
    transcripts.send(event).await.map_err(|_| Error::Cancelled)
}

struct LiveAudio {
    channels: usize,
    resampler: Option<LinearResampler>,
}

impl LiveAudio {
    fn new(format: LiveFormat) -> Result<Self> {
        if !(8_000..=48_000).contains(&format.sample_rate) || !(1..=2).contains(&format.channels) {
            return Err(Error::InvalidAudio(
                "expected mono or stereo PCM at 8–48 kHz",
            ));
        }
        let resampler = if format.sample_rate != SAMPLE_RATE {
            Some(
                LinearResampler::create(format.sample_rate as i32, SAMPLE_RATE as i32)
                    .ok_or_else(|| Error::Model("could not initialize audio resampling".into()))?,
            )
        } else {
            None
        };
        Ok(Self {
            channels: format.channels as usize,
            resampler,
        })
    }

    fn normalize(&mut self, pcm: &[i16], end: bool) -> Vec<f32> {
        let scale = 32768.0 * self.channels as f32;
        let mono: Vec<f32> = pcm
            .chunks_exact(self.channels)
            .map(|frame| frame.iter().map(|sample| f32::from(*sample)).sum::<f32>() / scale)
            .collect();
        match &self.resampler {
            Some(resampler) => resampler.resample(&mono, end),
            None => mono,
        }
    }
}

#[derive(Clone)]
pub(crate) struct Silero(VadModelConfig);

impl Silero {
    pub fn load(path: &Path) -> Result<Self> {
        let model =
            checked_asset(path, SILERO_SHA256).map_err(|error| Error::Model(error.to_string()))?;
        let silero = Self(VadModelConfig {
            silero_vad: SileroVadModelConfig {
                model: Some(model),
                threshold: 0.5,
                min_silence_duration: VAD_PAUSE_MS as f32 / 1_000.0,
                min_speech_duration: MIN_SPEECH_SECONDS,
                window_size: VAD_FRAME as i32,
                max_speech_duration: MAX_WINDOW_SAMPLES as f32 / SAMPLE_RATE as f32 + 1.0,
            },
            sample_rate: SAMPLE_RATE as i32,
            num_threads: 1,
            provider: Some("cpu".into()),
            ..Default::default()
        });
        silero.segmenter()?;
        Ok(silero)
    }

    fn segmenter(&self) -> Result<Segmenter> {
        let detector =
            VoiceActivityDetector::create(&self.0, self.0.silero_vad.max_speech_duration + 1.0)
                .ok_or_else(|| Error::Model("could not initialize Silero".into()))?;
        Ok(Segmenter {
            detector,
            pending: Vec::new(),
            real_samples: 0,
            detector_offset: 0,
            active_samples: 0,
            audio: VecDeque::with_capacity(LIVE_AUDIO_CAPACITY),
            tail_start: None,
            speech_gaps: SpeechGaps::default(),
            pause_from: None,
            rollover_end: None,
            rollover_pause_pending: false,
            pause_history: PauseHistory::default(),
            speech_start: None,
            active_pause: None,
            last_pause: 0,
            evidence: EvidenceCadence::default(),
            context: context_audio::Capture::default(),
            mode: LiveMode::default(),
        })
    }
}

struct Segmenter {
    detector: VoiceActivityDetector,
    pending: Vec<f32>,
    real_samples: u64,
    detector_offset: u64,
    active_samples: usize,
    audio: VecDeque<f32>,
    tail_start: Option<u64>,
    speech_gaps: SpeechGaps,
    pause_from: Option<u64>,
    rollover_end: Option<u64>,
    rollover_pause_pending: bool,
    pause_history: PauseHistory,
    speech_start: Option<u64>,
    active_pause: Option<PauseId>,
    last_pause: u64,
    evidence: EvidenceCadence,
    context: context_audio::Capture,
    mode: LiveMode,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum EvidenceAttempt {
    Opening,
    Retry,
}

impl EvidenceAttempt {
    fn source(self) -> EvidenceSource {
        match self {
            Self::Opening => EvidenceSource::OpeningWindow,
            Self::Retry => EvidenceSource::RetryWindow,
        }
    }

    fn required_samples(self) -> u64 {
        match self {
            Self::Opening => EVIDENCE_SPEECH_SAMPLES,
            Self::Retry => EVIDENCE_RETRY_SAMPLES,
        }
    }
}

#[derive(Clone, Copy)]
struct EvidenceScan {
    request: EvidenceRequest,
    attempt: EvidenceAttempt,
}

#[derive(Default)]
struct EvidenceCadence(Option<EvidenceScan>);

impl EvidenceCadence {
    fn ready(&self, request: EvidenceRequest, cursor: u64) -> Option<EvidenceScan> {
        let attempt = match self.0.filter(|scan| scan.request == request) {
            None => EvidenceAttempt::Opening,
            Some(scan) if scan.attempt == EvidenceAttempt::Opening => EvidenceAttempt::Retry,
            Some(_) => return None,
        };
        let available = cursor.saturating_sub(request.speech_start);
        (available >= attempt.required_samples()).then_some(EvidenceScan { request, attempt })
    }

    fn record(&mut self, scan: EvidenceScan) {
        self.0 = Some(scan);
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Boundary {
    Silence,
    Window,
}

struct AudioWindow {
    start_sample: u64,
    end_sample: u64,
    audio: DecodeAudio,
    pause: Option<PauseId>,
    speech_onset: Option<u64>,
    #[cfg(feature = "turn-replay")]
    trace: Option<PauseTrace>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PauseId(u64);

#[derive(Clone, Copy)]
struct RecognizedPause {
    pause: Option<PauseId>,
    end_sample: u64,
}

impl RecognizedPause {
    fn matches(self, pause: Option<PauseId>, end_sample: u64, retained: bool) -> bool {
        self.end_sample == end_sample && (self.pause == pause || (self.pause.is_none() && retained))
    }
}

struct PreviewDraft {
    id: PauseId,
    segment: TranscriptSegment,
}

enum SegmenterEvent {
    Candidate(AudioWindow),
    Resumed,
    Rollover(AudioWindow),
    RetainPaused,
    Ended,
    Committed,
    Notify(LiveEvent),
}

fn release_candidate(
    backlog_drained: bool,
    recognized: Option<RecognizedPause>,
    packet_events: &[SegmenterEvent],
) -> Option<RecognizedPause> {
    if !backlog_drained {
        return None;
    }
    if packet_events
        .iter()
        .any(|event| matches!(event, SegmenterEvent::Resumed))
    {
        return None;
    }
    recognized
}

impl Segmenter {
    fn discard_utterance(&mut self) {
        self.detector.reset();
        self.detector.clear();
        self.detector_offset = self.real_samples;
        self.pending.clear();
        self.audio.clear();
        self.active_samples = 0;
        self.tail_start = None;
        self.speech_gaps.reset();
        self.pause_from = None;
        self.rollover_end = None;
        self.rollover_pause_pending = false;
        self.pause_history = PauseHistory::default();
        self.speech_start = None;
        self.active_pause = None;
        self.evidence = EvidenceCadence::default();
        self.context.finish();
        if let Some(endpoint) = &mut self.mode.endpoint {
            endpoint.resume();
        }
    }
    fn accept(&mut self, audio: Vec<f32>, end: bool) -> Result<Vec<SegmenterEvent>> {
        self.real_samples += audio.len() as u64;
        let mut pending = std::mem::take(&mut self.pending);
        pending.extend(audio);
        let mut events = Vec::new();
        let processed = pending.len() / VAD_FRAME * VAD_FRAME;
        let next_frame_start = self.real_samples - pending.len() as u64;
        for (index, frame) in pending[..processed].chunks_exact(VAD_FRAME).enumerate() {
            let cursor = next_frame_start + ((index + 1) * VAD_FRAME) as u64;
            self.accept_frame(frame, cursor, &mut events)?;
        }
        pending.drain(..processed);
        if end {
            #[cfg(feature = "turn-replay")]
            if let (Some(endpoint), Some(pause_end)) = (&self.mode.endpoint, self.pause_from) {
                let decision_cursor = self.real_samples - pending.len() as u64;
                endpoint.observe_eof(self.real_samples, decision_cursor.saturating_sub(pause_end));
            }
            if let Some(endpoint) = &mut self.mode.endpoint {
                endpoint.resume();
            }
            self.retain_audio(&pending);
            pending.resize(VAD_FRAME, 0.0);
            self.detector.accept_waveform(&pending);
            self.detector.accept_waveform(&[0.0; VAD_CONTEXT_SAMPLES]);
            self.detector.flush();
            self.drain(&mut events, Boundary::Silence, self.real_samples, true)?;
            self.stop_speech(self.real_samples, &mut events);
            pending.clear();
            self.emit_context_audio(&mut events);
            events.push(SegmenterEvent::Ended);
        }
        self.pending = pending;
        Ok(events)
    }

    fn accept_frame(
        &mut self,
        frame: &[f32],
        cursor: u64,
        events: &mut Vec<SegmenterEvent>,
    ) -> Result<()> {
        self.retain_audio(frame);
        self.detector.accept_waveform(frame);
        self.retain_paused_window(cursor, events);
        let boundary = self.vad_boundary(self.detector.detected(), cursor, events);
        self.drain(events, boundary, cursor, false)?;
        self.score_rollover_pause(cursor, events)?;
        self.finish_silent_turn(cursor, None, events)?;
        Ok(())
    }

    fn vad_boundary(
        &mut self,
        detected: bool,
        cursor: u64,
        events: &mut Vec<SegmenterEvent>,
    ) -> Boundary {
        if !detected {
            self.active_samples = 0;
            return Boundary::Silence;
        }
        if self.speech_start.is_none() && self.mode.detect_boundaries() {
            self.speech_start = Some(cursor);
            #[cfg(feature = "turn-replay")]
            if let Some(trace) = &self.mode.trace {
                trace.speech_onset(cursor);
            }
            if self.mode.conversation_events {
                events.push(SegmenterEvent::Notify(LiveEvent::SpeechStarted {
                    sample: cursor,
                }));
            }
        }
        if let Some(end) = self.pause_from.take() {
            self.active_pause = None;
            if let Some(endpoint) = &mut self.mode.endpoint {
                let pause_samples = cursor.saturating_sub(end);
                self.pause_history.observe_resumption(pause_samples);
                #[cfg(feature = "turn-replay")]
                endpoint.observe_resumption(
                    cursor,
                    cursor.saturating_sub(VAD_FRAME as u64).saturating_sub(end),
                );
                endpoint.resume();
            }
            events.push(SegmenterEvent::Resumed);
        }
        self.active_samples += VAD_FRAME;
        let smart_endpoint = self.mode.endpoint.is_some();
        let tail_full = self
            .tail_start
            .is_some_and(|start| tail_needs_rollover_for(start, cursor, smart_endpoint));
        let active_limit = if smart_endpoint {
            MAX_ACTIVE_SAMPLES - MAX_SMART_PAUSE_SPAN as usize
        } else {
            MAX_ACTIVE_SAMPLES
        };
        if tail_full || self.active_samples >= active_limit {
            self.detector.flush();
            self.active_samples = 0;
            Boundary::Window
        } else {
            Boundary::Silence
        }
    }

    fn finish_silent_turn(
        &mut self,
        cursor: u64,
        recognized: Option<RecognizedPause>,
        events: &mut Vec<SegmenterEvent>,
    ) -> Result<()> {
        let Some(end) = self.pause_from else {
            return Ok(());
        };
        let can_release = !self.mode.collecting()
            && recognized.is_some_and(|ready| {
                ready.matches(self.active_pause, end, self.tail_start.is_none())
            });
        let terminal = if let Some(endpoint) = &mut self.mode.endpoint {
            let Some(verdict) = endpoint.poll(
                &self.pause_history,
                cursor.saturating_sub(end),
                can_release,
                #[cfg(feature = "turn-replay")]
                cursor,
            )?
            else {
                return Ok(());
            };
            if self.mode.conversation_events {
                events.push(SegmenterEvent::Notify(LiveEvent::EndpointScored {
                    probability: verdict.probability,
                    end_sample: end,
                    complete: verdict.release,
                }));
            }
            if !verdict.release {
                return Ok(());
            }
            #[cfg(feature = "turn-replay")]
            endpoint.observe_commit(cursor);
            endpoint.resume();
            SegmenterEvent::Committed
        } else if confirmed_silence(end, cursor) < TURN_SILENCE_SAMPLES {
            return Ok(());
        } else {
            SegmenterEvent::Ended
        };
        self.tail_start = None;
        self.speech_gaps.reset();
        self.pause_from = None;
        self.active_pause = None;
        self.rollover_end = None;
        self.rollover_pause_pending = false;
        self.pause_history = PauseHistory::default();
        self.stop_speech(end, events);
        self.emit_context_audio(events);
        events.push(terminal);
        Ok(())
    }

    fn release_after_packet(
        &mut self,
        backlog_drained: bool,
        recognized: Option<RecognizedPause>,
        events: &mut Vec<SegmenterEvent>,
    ) -> Result<()> {
        if self.mode.endpoint.is_some() {
            let Some(ready) = release_candidate(backlog_drained, recognized, events) else {
                return Ok(());
            };
            let cursor = self.real_samples - self.pending.len() as u64;
            self.finish_silent_turn(cursor, Some(ready), events)?;
        }
        Ok(())
    }

    fn retain_paused_window(&mut self, cursor: u64, events: &mut Vec<SegmenterEvent>) {
        if self.mode.endpoint.is_some()
            && self.pause_from.is_some()
            && self
                .tail_start
                .is_some_and(|start| tail_needs_rollover_for(start, cursor, true))
        {
            self.tail_start = None;
            if self.pause_from != self.rollover_end {
                events.push(SegmenterEvent::RetainPaused);
            }
        }
    }

    fn score_rollover_pause(
        &mut self,
        cursor: u64,
        events: &mut Vec<SegmenterEvent>,
    ) -> Result<()> {
        let Some(end) = self.rollover_end.filter(|_| self.rollover_pause_pending) else {
            return Ok(());
        };
        if self.detector.detected() {
            return Ok(());
        }
        if self.mode.endpoint.is_none() {
            self.rollover_pause_pending = false;
            self.pause_from = Some(end);
        } else if cursor.saturating_sub(end) >= VAD_PAUSE_SAMPLES {
            let start = end.saturating_sub(crate::smart_turn::AUDIO_LIMIT as u64);
            #[cfg(feature = "turn-replay")]
            let trace = self.mode.trace.as_ref().map(|trace| trace.begin_pause(end));
            self.start_pause_score(
                start,
                end,
                cursor,
                #[cfg(feature = "turn-replay")]
                trace,
            )?;
            self.rollover_pause_pending = false;
            self.pause_from = Some(end);
            self.stop_speech(end, events);
        }
        Ok(())
    }

    fn retain_audio(&mut self, audio: &[f32]) {
        let excess = (self.audio.len() + audio.len()).saturating_sub(LIVE_AUDIO_CAPACITY);
        self.audio.drain(..excess);
        self.audio.extend(audio.iter().copied());
    }

    fn drain(
        &mut self,
        events: &mut Vec<SegmenterEvent>,
        boundary: Boundary,
        cursor: u64,
        eof: bool,
    ) -> Result<()> {
        while let Some(segment) = self.detector.front() {
            self.detector.pop();
            let start = u64::try_from(segment.start())
                .map_err(|_| Error::Model("Silero produced a negative offset".into()))?
                + self.detector_offset;
            let end = (start + segment.n().max(0) as u64).min(cursor);
            if end <= start
                || self
                    .rollover_end
                    .is_some_and(|rollover_end| end <= rollover_end)
            {
                continue;
            }
            let start_sample = *self.tail_start.get_or_insert(start);
            if self.mode.endpoint.is_some() {
                self.speech_gaps.observe(start..end, start_sample);
                self.pause_history.observe_voice(start, end);
                #[cfg(feature = "turn-replay")]
                if let Some(trace) = &self.mode.trace {
                    trace.segment(start, end);
                }
            }
            let window = self.window(start_sample, end, cursor)?;
            if self.mode.capture_context {
                let head = cursor - self.audio.len() as u64;
                let range = (start_sample - head) as usize..(end - head) as usize;
                self.context
                    .append(start_sample, self.audio.range(range).copied());
            }
            match boundary {
                Boundary::Silence => {
                    let mut window = self.score_pause(window, eof, cursor)?;
                    if !eof && start_sample == start && self.rollover_end.is_none() {
                        window.speech_onset = self.speech_start;
                    }
                    self.stop_speech(end, events);
                    self.rollover_end = None;
                    self.rollover_pause_pending = false;
                    self.pause_from = Some(end);
                    events.push(SegmenterEvent::Candidate(window));
                }
                Boundary::Window => {
                    self.tail_start = Some(end.saturating_sub(OVERLAP_SAMPLES as u64));
                    self.rollover_end = Some(end);
                    self.rollover_pause_pending = true;
                    events.push(SegmenterEvent::Rollover(window));
                }
            }
        }
        Ok(())
    }

    fn preview(&self, window: &RecognizedWindow) -> Option<PreviewDraft> {
        if !self.mode.turn_previews || window.pause != self.active_pause {
            return None;
        }
        window.preview()
    }

    fn score_pause(&mut self, window: AudioWindow, eof: bool, cursor: u64) -> Result<AudioWindow> {
        let mut window = window;
        if !eof && self.mode.endpoint.is_some() {
            self.last_pause += 1;
            let id = PauseId(self.last_pause);
            self.active_pause = Some(id);
            window.pause = Some(id);
            #[cfg(feature = "turn-replay")]
            {
                window.trace = self
                    .mode
                    .trace
                    .as_ref()
                    .map(|trace| trace.begin_pause(window.end_sample));
            }
            self.start_pause_score(
                window.start_sample,
                window.end_sample,
                cursor,
                #[cfg(feature = "turn-replay")]
                window.trace.clone(),
            )?;
        }
        Ok(window)
    }

    fn start_pause_score(
        &mut self,
        start: u64,
        end: u64,
        cursor: u64,
        #[cfg(feature = "turn-replay")] trace: Option<PauseTrace>,
    ) -> Result<()> {
        let Some(endpoint) = &mut self.mode.endpoint else {
            return Ok(());
        };
        let head = cursor - self.audio.len() as u64;
        let span = score_audio_span(start.max(head), end, cursor);
        let indices = (span.start - head) as usize..(span.end - head) as usize;
        let snapshot = self.audio.range(indices).copied().collect();
        #[cfg(feature = "turn-replay")]
        if let Some(trace) = &trace {
            self.pause_history.trace(trace);
        }
        endpoint.start(
            snapshot,
            #[cfg(feature = "turn-replay")]
            trace,
            #[cfg(feature = "turn-replay")]
            cursor,
            #[cfg(feature = "turn-replay")]
            cursor.saturating_sub(end),
        )
    }

    fn evidence_audio(&self, request: EvidenceRequest) -> Option<(EvidenceScan, Vec<f32>)> {
        let start = self
            .speech_start
            .filter(|sample| *sample == request.speech_start)?;
        let cursor = self.real_samples - self.pending.len() as u64;
        let scan = self.evidence.ready(request, cursor)?;
        let head = cursor - self.audio.len() as u64;
        let lower = start.saturating_sub(VAD_LOOKBACK as u64).max(head);
        let upper = start + scan.attempt.required_samples();
        if lower >= upper {
            return None;
        }
        Some((
            scan,
            self.audio
                .range((lower - head) as usize..(upper - head) as usize)
                .copied()
                .collect(),
        ))
    }

    fn stop_speech(&mut self, sample: u64, events: &mut Vec<SegmenterEvent>) {
        if self.speech_start.take().is_some() && self.mode.conversation_events {
            events.push(SegmenterEvent::Notify(LiveEvent::SpeechStopped { sample }));
        }
    }

    fn emit_context_audio(&mut self, events: &mut Vec<SegmenterEvent>) {
        if let Some(audio) = self.context.finish() {
            events.push(SegmenterEvent::Notify(LiveEvent::ContextAudio(audio)));
        }
    }

    fn window(&self, start_sample: u64, end_sample: u64, cursor: u64) -> Result<AudioWindow> {
        let head = cursor - self.audio.len() as u64;
        if start_sample < head
            || end_sample <= start_sample
            || end_sample > cursor
            || end_sample - start_sample > MAX_WINDOW_SAMPLES as u64
        {
            return Err(Error::Model("Silero exceeded the live window bound".into()));
        }
        let audio = self
            .speech_gaps
            .prepare(&self.audio, head, start_sample..end_sample);
        Ok(AudioWindow {
            start_sample,
            end_sample,
            audio,
            pause: None,
            speech_onset: None,
            #[cfg(feature = "turn-replay")]
            trace: None,
        })
    }
}

fn confirmed_silence(speech_end: u64, cursor: u64) -> u64 {
    cursor
        .saturating_sub(speech_end)
        .saturating_sub(ONSET_LOOKAHEAD_SAMPLES)
}

fn tail_needs_rollover(start: u64, cursor: u64) -> bool {
    cursor.saturating_sub(start) >= MAX_TURN_TAIL
}

fn tail_needs_rollover_for(start: u64, cursor: u64, smart: bool) -> bool {
    if smart {
        return cursor.saturating_sub(start) >= MAX_SMART_TURN_TAIL;
    }
    tail_needs_rollover(start, cursor)
}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, time::Duration};
    use tokio::{sync::Semaphore, time::timeout};

    use crate::{
        scheduler::{Scheduler, Work},
        Limits,
    };

    use super::*;

    #[tokio::test]
    async fn rollover_publishes_a_completion_when_silence_produces_no_new_speech() {
        let scheduler = Scheduler::start(Limits::default(), || {
            Ok(|_: &[f32]| {
                Ok(Recognition {
                    text: "hello".into(),
                    tokens: vec!["hello".into()],
                    offsets: vec![0],
                })
            })
        })
        .unwrap();
        let (output, mut events) = mpsc::channel(4);
        let mut turn = LiveTurn::default();
        let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
        turn.rollover(audio_window(16_000), &mut decoder, &output)
            .await
            .unwrap();
        assert!(events.try_recv().is_err());
        turn.finish(&mut decoder, &output).await.unwrap();
        assert_eq!(
            events.recv().await,
            Some(LiveEvent::Transcript(TranscriptSegment {
                text: "hello".into(),
                start_sample: 200,
                end_sample: 16_200,
            }))
        );
        assert_eq!(
            events.recv().await,
            Some(LiveEvent::UtteranceCompleted { end_sample: 16_200 })
        );
    }

    #[test]
    fn pause_uses_audio_clock_and_leaves_room_to_detect_resumption_at_each_boundary() {
        let end = SAMPLE_RATE as u64;
        for boundary in [TURN_SILENCE_SAMPLES, VAD_PAUSE_SAMPLES] {
            assert!(confirmed_silence(end, end + boundary) < boundary);
            assert_eq!(
                confirmed_silence(end, end + boundary + ONSET_LOOKAHEAD_SAMPLES),
                boundary
            );
        }
    }

    #[test]
    fn early_decodes_report_their_attempt_only_to_the_current_candidate() {
        let request = EvidenceRequest {
            speech_start: 2_048,
            candidate_id: 3,
        };
        for (attempt, source) in [
            (EvidenceAttempt::Opening, EvidenceSource::OpeningWindow),
            (EvidenceAttempt::Retry, EvidenceSource::RetryWindow),
        ] {
            let mut decode = Decoded::Evidence {
                scan: EvidenceScan { request, attempt },
                text: "Wait please.".into(),
            };
            assert_eq!(decode.take_interruption_evidence(None), None);
            assert_eq!(
                decode.take_interruption_evidence(Some(request)),
                Some(LiveEvent::InterruptionEvidence {
                    request,
                    source,
                    text: "Wait please.".into()
                })
            );
        }
    }

    #[test]
    fn only_a_matching_pause_decode_can_supply_interruption_evidence() {
        let window = RecognizedWindow {
            start_sample: 0,
            end_sample: 8_000,
            pause: Some(PauseId(4)),
            speech_onset: Some(2_048),
            recognition: Recognition {
                text: "Stop.".into(),
                tokens: Vec::new(),
                offsets: Vec::new(),
            },
        };
        let request = EvidenceRequest {
            speech_start: 2_048,
            candidate_id: 3,
        };
        let mut decode = Decoded::Final(window);
        let evidence = Some(LiveEvent::InterruptionEvidence {
            request,
            source: EvidenceSource::PausedSpeech,
            text: "Stop.".into(),
        });
        assert_eq!(decode.take_interruption_evidence(Some(request)), evidence);
        assert_eq!(
            decode.take_interruption_evidence(Some(EvidenceRequest {
                speech_start: 4_096,
                candidate_id: 4
            })),
            None
        );
        assert_eq!(decode.take_interruption_evidence(None), None);
        let Decoded::Final(window) = decode else {
            unreachable!()
        };
        let mut decode = Decoded::Final(RecognizedWindow {
            speech_onset: None,
            ..window
        });
        assert_eq!(decode.take_interruption_evidence(Some(request)), None);
    }

    #[test]
    fn an_unresolved_interruption_gets_one_longer_scan_and_no_more() {
        let mut cadence = EvidenceCadence::default();
        let request = EvidenceRequest {
            speech_start: 2_048,
            candidate_id: 3,
        };
        let opening = request.speech_start + EVIDENCE_SPEECH_SAMPLES;
        let retry = request.speech_start + EVIDENCE_RETRY_SAMPLES;
        assert!(cadence.ready(request, opening - 1).is_none());
        let scan = cadence.ready(request, opening).unwrap();
        assert_eq!(scan.attempt, EvidenceAttempt::Opening);
        cadence.record(scan);
        assert!(cadence.ready(request, retry - 1).is_none());
        let scan = cadence.ready(request, retry).unwrap();
        assert_eq!(scan.attempt, EvidenceAttempt::Retry);
        cadence.record(scan);
        assert!(cadence.ready(request, retry + 16_000).is_none());
        let next = EvidenceRequest {
            candidate_id: 4,
            ..request
        };
        assert_eq!(
            cadence.ready(next, opening).unwrap().attempt,
            EvidenceAttempt::Opening
        );
    }

    #[test]
    fn resetting_the_evidence_request_rejects_a_queued_result() {
        let control = EvidenceControl(watch::channel(None).0);
        let request = EvidenceRequest {
            speech_start: 16_000,
            candidate_id: 3,
        };
        control.request(Some(request));
        assert!(control.accepts(request));
        control.request(None);
        assert!(!control.accepts(request));
        let resumed = EvidenceRequest {
            speech_start: 32_000,
            ..request
        };
        control.request(Some(resumed));
        assert!(!control.accepts(request));
        assert!(control.accepts(resumed));
    }

    #[test]
    fn rolling_window_keeps_space_for_a_late_pause_and_its_resumption() {
        let start = 1_000;
        let cursor = start + MAX_TURN_TAIL;
        assert!(!tail_needs_rollover(start, cursor - 1));
        assert!(tail_needs_rollover(start, cursor));
        assert!(
            cursor + TURN_SILENCE_SAMPLES + ONSET_LOOKAHEAD_SAMPLES + VAD_FRAME as u64
                <= start + MAX_WINDOW_SAMPLES as u64
        );
        let smart_cursor = start + MAX_SMART_TURN_TAIL;
        assert!(!tail_needs_rollover_for(start, smart_cursor - 1, true));
        assert!(tail_needs_rollover_for(start, smart_cursor, true));
        assert!(
            smart_cursor + MAX_SMART_PAUSE_SPAN + VAD_FRAME as u64
                <= start + MAX_WINDOW_SAMPLES as u64
        );
    }

    #[test]
    fn a_rollover_close_to_the_last_word_survives_the_vad_hangover() {
        let silero_model = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../src/vox/streaming/assets/silero_vad.onnx");
        let mut segmenter = Silero::load(&silero_model).unwrap().segmenter().unwrap();
        let end = VAD_FRAME as u64;
        segmenter.real_samples = end;
        segmenter.tail_start = Some(0);
        segmenter.rollover_end = Some(end);
        segmenter.rollover_pause_pending = true;
        let mut events = Vec::new();
        for frame in 1..=4 {
            let cursor = end + frame * VAD_FRAME as u64;
            assert!(matches!(
                segmenter.vad_boundary(true, cursor, &mut events),
                Boundary::Silence
            ));
            assert!(events.is_empty());
        }
        let silence = (TURN_SILENCE_SAMPLES + ONSET_LOOKAHEAD_SAMPLES) as usize;
        let events = segmenter.accept(vec![0.0; silence], false).unwrap();
        assert!(matches!(events.as_slice(), [SegmenterEvent::Ended]));
        assert_eq!(segmenter.tail_start, None);
        assert_eq!(segmenter.rollover_end, None);
    }

    #[tokio::test]
    async fn early_decode_is_not_published_until_pause_ends() {
        let scheduler = Scheduler::start(Limits::default(), || Ok(recognized_length)).unwrap();
        let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
        let mut turn = LiveTurn::default();
        let (output, mut events) = mpsc::channel(4);

        turn.set_candidate(audio_window(8_000), &mut decoder);
        turn.start_candidate(&mut decoder);
        let Some(Decoded::Final(window)) = decoder.completed().await.unwrap() else {
            panic!("expected final decode");
        };
        turn.accept_decode(window);
        assert!(events.try_recv().is_err());

        turn.finish(&mut decoder, &output).await.unwrap();
        assert_final(&mut events, 8_000);
    }

    #[test]
    fn a_ready_transcript_must_belong_to_the_current_pause() {
        let recognized = RecognizedPause {
            pause: Some(PauseId(3)),
            end_sample: 8_000,
        };
        assert!(recognized.matches(Some(PauseId(3)), 8_000, false));
        assert!(!recognized.matches(Some(PauseId(4)), 8_000, true));
        assert!(!recognized.matches(Some(PauseId(3)), 16_000, false));
        let retained = RecognizedPause {
            pause: None,
            end_sample: recognized.end_sample,
        };
        assert!(!retained.matches(Some(PauseId(3)), 8_000, false));
        assert!(retained.matches(Some(PauseId(3)), 8_000, true));
        assert!(retained.matches(None, 8_000, false));
    }

    #[test]
    fn a_ready_transcript_cannot_commit_a_pause_when_accepted_audio_resumes_speech() {
        let recognized = Some(RecognizedPause {
            pause: Some(PauseId(3)),
            end_sample: 8_000,
        });
        let mut events = vec![SegmenterEvent::Notify(LiveEvent::EndpointScored {
            probability: 0.1,
            end_sample: 8_000,
            complete: false,
        })];
        assert!(release_candidate(true, recognized, &events).is_some());
        assert!(release_candidate(false, recognized, &events).is_none());
        events.push(SegmenterEvent::Resumed);
        assert!(release_candidate(true, recognized, &events).is_none());
    }

    #[tokio::test]
    async fn automatic_release_does_not_dispatch_an_unrecognized_window() {
        let (scheduler, _gate, mut windows) = gated_recording_of_decodes();
        let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
        let mut turn = LiveTurn::default();
        let (output, mut events) = mpsc::channel(4);
        turn.set_candidate(audio_window(8_000), &mut decoder);
        let outcome = timeout(
            Duration::from_secs(2),
            turn.commit_ready(&mut decoder, &output),
        )
        .await
        .expect("automatic release must not wait for recognition");
        assert!(matches!(outcome, Err(Error::Model(_))));
        assert!(windows.try_recv().is_err());
        assert!(events.try_recv().is_err());
    }

    #[tokio::test]
    async fn a_long_pause_retains_its_words_without_committing_until_later_speech() {
        let scheduler = Scheduler::start(Limits::default(), || Ok(recognized_length)).unwrap();
        let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
        let mut turn = LiveTurn::default();
        let (output, mut events) = mpsc::channel(4);
        turn.accept_decode(RecognizedWindow {
            start_sample: 0,
            end_sample: 8_000,
            pause: Some(PauseId(1)),
            speech_onset: None,
            recognition: recognized_length(&[0.0; 8_000]).unwrap(),
        });
        turn.retain_paused(&mut decoder, &output).await.unwrap();
        assert!(events.try_recv().is_err());
        turn.resume(&mut decoder);
        turn.accept_decode(RecognizedWindow {
            start_sample: 320_000,
            end_sample: 328_000,
            pause: Some(PauseId(2)),
            speech_onset: None,
            recognition: recognized_length(&[0.0; 8_000]).unwrap(),
        });
        turn.commit_ready(&mut decoder, &output).await.unwrap();
        for (start_sample, end_sample) in [(0, 8_000), (320_000, 328_000)] {
            assert_eq!(
                events.recv().await,
                Some(LiveEvent::Transcript(TranscriptSegment {
                    text: "8000".into(),
                    start_sample,
                    end_sample,
                }))
            );
        }
        assert_eq!(
            events.recv().await,
            Some(LiveEvent::UtteranceCompleted {
                end_sample: 328_000
            })
        );
    }

    #[tokio::test]
    async fn a_ready_commit_never_invents_a_preview() {
        let scheduler = Scheduler::start(Limits::default(), || Ok(recognized_length)).unwrap();
        let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
        for already_offered in [false, true] {
            let mut turn = LiveTurn::default();
            let (output, mut events) = mpsc::channel(4);
            let window = RecognizedWindow {
                start_sample: 200,
                end_sample: 8_200,
                pause: Some(PauseId(1)),
                speech_onset: None,
                recognition: recognized_length(&[0.0; 8_000]).unwrap(),
            };
            if already_offered {
                turn.offer_preview(window.preview().unwrap(), &output);
            }
            turn.accept_decode(window);
            turn.commit_ready(&mut decoder, &output).await.unwrap();
            if already_offered {
                assert!(matches!(
                    events.recv().await,
                    Some(LiveEvent::TurnPreview { id: 1, .. })
                ));
            }
            assert_final(&mut events, 8_000);
        }
    }

    #[tokio::test]
    async fn final_decode_shortens_a_gap_but_publishes_the_original_turn_span() {
        let rate = u64::from(SAMPLE_RATE);
        let scheduler = Scheduler::start(Limits::default(), || {
            Ok(|audio: &[f32]| {
                Ok(Recognition {
                    text: audio.len().to_string(),
                    tokens: vec![audio.len().to_string()],
                    offsets: vec![SAMPLE_RATE * 2],
                })
            })
        })
        .unwrap();
        let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
        let mut turn = LiveTurn::default();
        let (output, mut events) = mpsc::channel(4);
        let audio = std::iter::repeat_n(0.0, (5 * rate) as usize).collect();
        let mut gaps = SpeechGaps::default();
        gaps.observe(0..rate, 0);
        gaps.observe(4 * rate..5 * rate, 0);
        let mut window = audio_window(0);
        window.end_sample = window.start_sample + 5 * rate;
        window.audio = gaps.prepare(&audio, 0, 0..5 * rate);

        turn.set_candidate(window, &mut decoder);
        turn.start_candidate(&mut decoder);
        let Some(Decoded::Final(recognized)) = decoder.completed().await.unwrap() else {
            panic!("expected final decode");
        };
        assert_eq!(recognized.recognition.text, "41600");
        assert_eq!(recognized.recognition.offsets, [SAMPLE_RATE * 44 / 10]);
        turn.accept_decode(recognized);
        assert!(events.try_recv().is_err());
        turn.finish(&mut decoder, &output).await.unwrap();
        assert!(matches!(
            events.try_recv().unwrap(),
            LiveEvent::Transcript(segment) if segment.start_sample == 200 && segment.end_sample == 200 + 5 * rate
        ));
        assert_eq!(
            events.try_recv().unwrap(),
            LiveEvent::UtteranceCompleted {
                end_sample: 200 + 5 * rate
            }
        );
    }

    #[tokio::test]
    async fn pause_final_replaces_in_flight_interruption_evidence() {
        let (scheduler, gate, mut windows) = gated_recording_of_decodes();
        let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
        let mut turn = LiveTurn::default();
        let (output, mut events) = mpsc::channel(4);
        decoder.start_evidence(
            EvidenceScan {
                request: EvidenceRequest {
                    speech_start: 200,
                    candidate_id: 1,
                },
                attempt: EvidenceAttempt::Opening,
            },
            vec![0.1; 8_000],
        );
        tokio::select! {
            window = windows.recv() => assert_eq!(window, Some(8_000)),
            _ = decoder.completed() => panic!("evidence finished before release"),
        }
        turn.set_candidate(audio_window(20_000), &mut decoder);
        gate.add_permits(2);
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            turn.finish(&mut decoder, &output),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(windows.try_recv().unwrap(), 20_000);
        assert_final(&mut events, 20_000);
    }

    #[tokio::test]
    async fn speech_resumption_removes_a_superseded_decode_from_the_gpu_queue() {
        assert_queued_decode_is_removed(QueuedDecode::PauseTranscript).await;
    }

    #[tokio::test]
    async fn revoked_interruption_evidence_is_removed_from_the_gpu_queue() {
        assert_queued_decode_is_removed(QueuedDecode::InterruptionEvidence).await;
    }

    enum QueuedDecode {
        PauseTranscript,
        InterruptionEvidence,
    }

    async fn assert_queued_decode_is_removed(queued: QueuedDecode) {
        let gpu = vox_runtime::Gpu::start().unwrap();
        let (entered, running) = tokio::sync::oneshot::channel();
        let (release, blocked) = tokio::sync::oneshot::channel();
        let blocker = tokio::spawn({
            let gpu = gpu.clone();
            async move {
                gpu.run(
                    vox_runtime::Engine::Synthesis,
                    vox_runtime::Class::ReplyOpening,
                    1,
                    async {
                        entered.send(()).unwrap();
                        blocked.await.unwrap();
                    },
                )
                .await
                .unwrap();
            }
        });
        timeout(Duration::from_secs(2), running)
            .await
            .unwrap()
            .unwrap();
        let (entered, mut decoded) = mpsc::unbounded_channel();
        let scheduler = Scheduler::start_on(gpu, Limits::default(), move |audio| {
            let entered = entered.clone();
            async move {
                entered.send(audio.len()).unwrap();
                recognized_length(&audio)
            }
        });
        let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
        let mut turn = LiveTurn::default();
        let (output, mut events) = mpsc::channel(4);
        let request = EvidenceRequest {
            speech_start: 200,
            candidate_id: 1,
        };
        match queued {
            QueuedDecode::InterruptionEvidence => decoder.start_evidence(
                EvidenceScan {
                    request,
                    attempt: EvidenceAttempt::Opening,
                },
                vec![0.1; 8_000],
            ),
            QueuedDecode::PauseTranscript => {
                turn.set_candidate(audio_window(8_000), &mut decoder);
                turn.start_candidate(&mut decoder);
            }
        }
        {
            let mut first_decode = std::pin::pin!(decoder.completed());
            assert!(
                std::future::poll_fn(|cx| {
                    std::task::Poll::Ready(first_decode.as_mut().poll(cx).is_pending())
                })
                .await
            );
        }
        assert_eq!(scheduler.load().pending_windows, 1);

        decoder.discard_revoked_evidence(Some(request));
        assert_eq!(scheduler.load().pending_windows, 1);
        decoder.discard_revoked_evidence(None);
        if matches!(queued, QueuedDecode::PauseTranscript) {
            assert_eq!(scheduler.load().pending_windows, 1);
            turn.resume(&mut decoder);
        }
        assert_eq!(scheduler.load().pending_windows, 0);
        turn.set_candidate(audio_window(20_000), &mut decoder);
        release.send(()).unwrap();
        timeout(Duration::from_secs(2), turn.finish(&mut decoder, &output))
            .await
            .unwrap()
            .unwrap();
        timeout(Duration::from_secs(2), blocker)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(decoded.try_recv().unwrap(), 20_000);
        assert!(decoded.try_recv().is_err());
        assert_final(&mut events, 20_000);
    }

    #[tokio::test]
    async fn spoken_continuation_during_inference_discards_the_earlier_result() {
        assert_replaced_decode(true).await;
    }

    #[tokio::test]
    async fn replacement_at_eof_discards_the_earlier_result_without_a_resume_event() {
        assert_replaced_decode(false).await;
    }

    async fn assert_replaced_decode(with_resume: bool) {
        let (scheduler, gate, mut windows) = gated_recording_of_decodes();
        let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
        let mut turn = LiveTurn::default();
        let (output, mut events) = mpsc::channel(4);

        turn.set_candidate(audio_window(8_000), &mut decoder);
        turn.start_candidate(&mut decoder);
        tokio::select! {
            window = windows.recv() => assert_eq!(window, Some(8_000)),
            _ = decoder.completed() => panic!("first decode finished before release"),
        }
        if with_resume {
            turn.resume(&mut decoder);
        }
        turn.set_candidate(audio_window(20_000), &mut decoder);
        turn.start_candidate(&mut decoder);
        gate.add_permits(2);

        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            turn.finish(&mut decoder, &output),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(windows.try_recv().unwrap(), 20_000);
        assert!(windows.try_recv().is_err());
        assert_final(&mut events, 20_000);
    }

    fn gated_recording_of_decodes() -> (
        Arc<Scheduler>,
        Arc<Semaphore>,
        mpsc::UnboundedReceiver<usize>,
    ) {
        let gate = Arc::new(Semaphore::new(0));
        let (entered, windows) = mpsc::unbounded_channel();
        let decoder_gate = gate.clone();
        let scheduler = Scheduler::start_on(
            vox_runtime::Gpu::start().unwrap(),
            Limits::default(),
            move |audio| {
                let decoder_gate = decoder_gate.clone();
                let entered = entered.clone();
                async move {
                    entered.send(audio.len()).unwrap();
                    decoder_gate.acquire().await.unwrap().forget();
                    recognized_length(&audio)
                }
            },
        );
        (scheduler, gate, windows)
    }

    fn audio_window(samples: usize) -> AudioWindow {
        AudioWindow {
            start_sample: 200,
            end_sample: 200 + samples as u64,
            audio: DecodeAudio::unchanged(vec![0.1; samples]),
            pause: None,
            speech_onset: None,
            #[cfg(feature = "turn-replay")]
            trace: None,
        }
    }

    fn recognized_length(audio: &[f32]) -> Result<Recognition> {
        Ok(Recognition {
            text: audio.len().to_string(),
            tokens: Vec::new(),
            offsets: Vec::new(),
        })
    }

    fn assert_final(events: &mut mpsc::Receiver<LiveEvent>, samples: u64) {
        let end_sample = 200 + samples;
        assert_eq!(
            events.try_recv().unwrap(),
            LiveEvent::Transcript(TranscriptSegment {
                text: samples.to_string(),
                start_sample: 200,
                end_sample,
            })
        );
        assert_eq!(
            events.try_recv().unwrap(),
            LiveEvent::UtteranceCompleted { end_sample }
        );
        assert!(events.try_recv().is_err());
    }
}
