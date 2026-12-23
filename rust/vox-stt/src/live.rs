mod silence;

use std::{collections::VecDeque, future::Future, path::Path, pin::Pin};

use sherpa_onnx::{SileroVadModelConfig, VadModelConfig, VoiceActivityDetector};
use tokio::{
    runtime::Handle,
    sync::{mpsc, watch},
    task::{AbortHandle, JoinHandle},
};

use crate::context_audio::{self, ContextAudio};
use crate::pcm::PcmNormalizer;
use crate::stitch::{Stitcher, Window, OVERLAP_SAMPLES};
use crate::{parakeet::Recognition, scheduler::Admission, Error, Result, TranscriptSegment};
use crate::{
    turn_endpoint::{score_audio_span, PauseHistory, TurnEndpoint},
    ConversationOptions, PartialCadence, SmartTurn, StreamingOptions, MAX_WINDOW_SAMPLES,
    SAMPLE_RATE,
};
use vox_runtime::cuda::checked_asset;

use self::silence::{DecodeAudio, SpeechGaps};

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
    StreamPartial {
        segment: TranscriptSegment,
        speech_start: u64,
        processing_ms: u32,
    },
    TurnPreview {
        id: u64,
        segment: TranscriptSegment,
    },
    UtteranceCompleted {
        end_sample: u64,
    },
    ContextAudio(ContextAudio),
    /// The current utterance could not be decoded, because the worker was
    /// interrupted or rejected its audio, and was dropped; the session continues.
    UtteranceDiscarded,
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
    word_timestamps: bool,
    partials: Option<PartialCadence>,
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
    let mut audio = LiveFormat {
        sample_rate: SAMPLE_RATE,
        channels: 1,
    }
    .normalizer()?;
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
        options: StreamingOptions,
    ) -> Result<Self> {
        Self::start(
            admission,
            silero,
            format,
            LiveMode {
                conversation_events: true,
                word_timestamps: options.word_timestamps,
                capture_context: options.capture_context,
                partials: options.partials,
                ..LiveMode::default()
            },
        )
    }

    pub(crate) fn conversation(
        admission: Admission,
        silero: &Silero,
        format: LiveFormat,
        model: SmartTurn,
        options: ConversationOptions,
    ) -> Result<Self> {
        Self::start(
            admission,
            silero,
            format,
            LiveMode {
                endpoint: Some(TurnEndpoint::new(model)),
                conversation_events: true,
                turn_previews: options.turn_previews,
                capture_context: options.capture_context,
                word_timestamps: options.word_timestamps,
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
        let slot = admission.hold_slot();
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
                slot,
            },
            output: LiveOutput {
                segments,
                worker: Some(worker),
            },
        })
    }
}

enum Input {
    Pcm { values: Vec<i16>, rate: u32 },
    Normalized(Vec<f32>),
    End,
}

pub struct LiveInput {
    samples: mpsc::Sender<Input>,
    abort: Option<AbortHandle>,
    format: LiveFormat,
    evidence: watch::Sender<Option<EvidenceRequest>>,
    slot: std::sync::Arc<tokio::sync::OwnedSemaphorePermit>,
}

impl LiveInput {
    pub async fn send_encoded(
        &mut self,
        data: &[u8],
        format: Option<crate::RecordingFormat>,
    ) -> Result<()> {
        if data.is_empty() || data.len() > crate::MAX_LIVE_ENCODED_BYTES {
            return Err(Error::InvalidAudio(
                "Expected an encoded audio message up to 512 KiB",
            ));
        }
        let mut audio = crate::recording::decode_audio_chunk(
            data,
            self.slot.clone(),
            format,
            SAMPLE_RATE as usize * 2,
        )
        .await?;
        crate::recording::normalize_encoded(&mut audio);
        for chunk in audio.chunks(SAMPLE_RATE as usize * MAX_PACKET_MS / 1000) {
            self.samples
                .send(Input::Normalized(chunk.to_vec()))
                .await
                .map_err(|_| Error::Closed)?;
        }
        Ok(())
    }

    pub fn evidence_control(&self) -> EvidenceControl {
        EvidenceControl(self.evidence.clone())
    }

    pub async fn send_pcm16(&mut self, interleaved: &[i16]) -> Result<()> {
        self.send_pcm16_at_rate(interleaved, self.format.sample_rate)
            .await
    }

    pub async fn send_pcm16_at_rate(&mut self, interleaved: &[i16], rate: u32) -> Result<()> {
        let channels = self.format.channels as usize;
        if !(8_000..=48_000).contains(&rate)
            || interleaved.is_empty()
            || interleaved.len() % channels != 0
            || interleaved.len() / channels > rate as usize * MAX_PACKET_MS / 1000
        {
            return Err(Error::InvalidAudio(
                "expected complete PCM frames, at most 200 ms per packet",
            ));
        }
        let slot = self.samples.reserve().await.map_err(|_| Error::Closed)?;
        slot.send(Input::Pcm {
            values: interleaved.to_vec(),
            rate,
        });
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
    let mut turn = LiveTurn {
        word_timestamps: processor.segmenter.mode.word_timestamps,
        ..LiveTurn::default()
    };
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
                    Err(error) if error.is_utterance_scoped() => {
                        turn.discard_utterance(&mut processor.segmenter, &transcripts).await?;
                        continue;
                    }
                    result => result?,
                };
                if let Some(mut decoded) = result {
                    let active = *evidence.borrow();
                    if let Some(event) = decoded.take_interruption_evidence(active) {
                        emit(&transcripts, event).await?;
                    }
                    match decoded {
                        Decoded::Final(window) => turn.accept_decode(window),
                        Decoded::Partial { segment, speech_start, processing_ms } if frames.is_empty()
                            && processor.segmenter.speech_start == Some(speech_start) => {
                                let _ = transcripts.try_send(LiveEvent::StreamPartial { segment, speech_start, processing_ms });
                            },
                        _ => (),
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
            if result.as_ref().is_err_and(Error::is_utterance_scoped) {
                turn.discard_utterance(&mut processor.segmenter, &transcripts)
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
        } else if backlog_drained && !decoder.is_running() {
            if let Some((span, samples)) = processor.segmenter.partial_audio() {
                decoder.start_partial(span, samples);
            }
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
        let end = matches!(packet, Input::End);
        let samples = self.audio.accept(packet)?;
        let events = self.segmenter.accept(samples, end)?;
        let evidence = request.and_then(|request| self.segmenter.evidence_audio(request));
        Ok(ProcessedInput {
            processor: self,
            events,
            evidence,
        })
    }
}

struct LiveAudio {
    channels: u8,
    pcm: Option<(u32, PcmNormalizer)>,
}

impl LiveAudio {
    fn new(format: LiveFormat) -> Result<Self> {
        Ok(Self {
            channels: format.channels,
            pcm: Some((format.sample_rate, format.normalizer()?)),
        })
    }

    fn accept(&mut self, input: Input) -> Result<Vec<f32>> {
        match input {
            Input::Pcm { values, rate } => self.normalize_pcm(&values, rate),
            Input::Normalized(samples) => {
                let mut tail = self.flush_pcm();
                if tail.is_empty() {
                    return Ok(samples);
                }
                tail.extend(samples);
                Ok(tail)
            }
            Input::End => Ok(self.flush_pcm()),
        }
    }

    fn normalize_pcm(&mut self, values: &[i16], rate: u32) -> Result<Vec<f32>> {
        if let Some((active_rate, normalizer)) = &mut self.pcm {
            if *active_rate == rate {
                return Ok(normalizer.normalize(values, false));
            }
        }
        let mut next = PcmNormalizer::new(rate, usize::from(self.channels))?;
        let mut samples = self.flush_pcm();
        samples.extend(next.normalize(values, false));
        self.pcm = Some((rate, next));
        Ok(samples)
    }

    fn flush_pcm(&mut self) -> Vec<f32> {
        self.pcm
            .take()
            .map(|(_, mut pcm)| pcm.normalize(&[], true))
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod live_audio_tests {
    use super::*;

    #[test]
    fn changing_rate_and_encoding_emits_the_complete_audio_in_order() {
        let mut audio = LiveAudio::new(LiveFormat {
            sample_rate: 48_000,
            channels: 1,
        })
        .unwrap();
        let first = vec![12_000; 960];
        let encoded = vec![0.1; 352];
        let second = vec![-9_000; 480];
        let third = vec![6_000; 960];
        let mut actual = Vec::new();
        for packet in [
            Input::Pcm {
                values: first[..480].to_vec(),
                rate: 48_000,
            },
            Input::Pcm {
                values: first[480..].to_vec(),
                rate: 48_000,
            },
            Input::Normalized(encoded.clone()),
            Input::Pcm {
                values: second.clone(),
                rate: 24_000,
            },
            Input::Pcm {
                values: third.clone(),
                rate: 48_000,
            },
            Input::End,
        ] {
            actual.extend(audio.accept(packet).unwrap());
        }
        let mut expected = PcmNormalizer::new(48_000, 1)
            .unwrap()
            .normalize(&first, true);
        expected.extend(encoded);
        expected.extend(
            PcmNormalizer::new(24_000, 1)
                .unwrap()
                .normalize(&second, true),
        );
        expected.extend(
            PcmNormalizer::new(48_000, 1)
                .unwrap()
                .normalize(&third, true),
        );
        assert_eq!(actual.len(), 320 + 352 + 320 + 320);
        assert_eq!(actual.len(), expected.len());
        assert!(actual
            .iter()
            .zip(expected)
            .all(|(sample, expected)| (sample - expected).abs() < 1e-6));
    }
}

#[derive(Default)]
struct LiveTurn {
    candidate: Option<Candidate>,
    stitched: Option<StitchedTurn>,
    offered_preview: Option<PauseId>,
    word_timestamps: bool,
    #[cfg(feature = "turn-replay")]
    trace: Option<Trace>,
}

enum Candidate {
    Pending(AudioWindow),
    Recognized(RecognizedWindow),
}

enum Decoded {
    Final(RecognizedWindow),
    Evidence {
        scan: EvidenceScan,
        text: String,
    },
    Partial {
        segment: TranscriptSegment,
        speech_start: u64,
        processing_ms: u32,
    },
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
    async fn discard_utterance(
        &mut self,
        segmenter: &mut Segmenter,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) -> Result<()> {
        self.candidate = None;
        self.stitched = None;
        self.offered_preview = None;
        segmenter.discard_utterance();
        emit(transcripts, LiveEvent::UtteranceDiscarded).await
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
            if let Some(part) = self.stitched.take() {
                if let Some(segment) = part.stitcher.finish()? {
                    emit(transcripts, LiveEvent::Transcript(segment)).await?;
                }
            }
        }
        let word_timestamps = self.word_timestamps;
        let stitched = self.stitched.get_or_insert_with(|| StitchedTurn {
            stitcher: Stitcher::starting_at(window.start_sample)
                .with_word_timestamps(word_timestamps),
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
        decoder.cancel_partial_request();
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
                let window = Window::from_recognition(recognition, start_sample, end_sample);
                if let Some(segment) = window.into_segment(self.word_timestamps)? {
                    emit(transcripts, LiveEvent::Transcript(segment)).await?;
                }
                return emit(transcripts, LiveEvent::UtteranceCompleted { end_sample }).await;
            }
        }
        self.offered_preview = None;
        if let Some(stitched) = self.stitched.take() {
            if let Some(segment) = stitched.stitcher.finish()? {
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
    Partial(PartialSpan),
}

#[derive(Clone, Copy)]
struct PartialSpan {
    start_sample: u64,
    end_sample: u64,
    speech_start: u64,
    word_timestamps: bool,
    started: std::time::Instant,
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
                words: Vec::new(),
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

    fn start_partial(&mut self, span: PartialSpan, audio: Vec<f32>) {
        self.dispatch(
            DecodeAudio::unchanged(audio),
            DecodePurpose::Partial(span),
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
                    DecodePurpose::Evidence(_) | DecodePurpose::Partial(_) => {
                        job_admission.decode_evidence(samples).await
                    }
                    DecodePurpose::Final(_) => {
                        let mut result = job_admission
                            .decode_live_final(
                                samples,
                                #[cfg(feature = "turn-replay")]
                                trace,
                            )
                            .await?;
                        offsets.restore(&mut result);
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

    fn cancel_partial_request(&mut self) {
        if matches!(self, Self::Running(running) if matches!(running.purpose, DecodePurpose::Partial(_)))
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
        let optional_skipped = match purpose {
            DecodePurpose::Partial(_) => result.is_err(),
            DecodePurpose::Evidence(_) => result
                .as_ref()
                .is_err_and(|error| matches!(error, Error::Busy) || error.is_utterance_scoped()),
            DecodePurpose::Final(_) => false,
        };
        *self = if result.is_ok()
            || optional_skipped
            || result.as_ref().is_err_and(Error::is_utterance_scoped)
        {
            Self::Idle(admission)
        } else {
            Self::Failed
        };
        if optional_skipped {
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
            DecodePurpose::Partial(span) => {
                return Ok(Window::from_recognition(
                    recognition,
                    span.start_sample,
                    span.end_sample,
                )
                .into_segment(span.word_timestamps)
                .ok()
                .flatten()
                .map(|segment| Decoded::Partial {
                    segment,
                    speech_start: span.speech_start,
                    processing_ms: u32::try_from(span.started.elapsed().as_millis())
                        .unwrap_or(u32::MAX),
                }));
            }
        }))
    }
}

async fn emit(transcripts: &mpsc::Sender<LiveEvent>, event: LiveEvent) -> Result<()> {
    transcripts.send(event).await.map_err(|_| Error::Cancelled)
}

impl LiveFormat {
    fn normalizer(self) -> Result<PcmNormalizer> {
        if !(8_000..=48_000).contains(&self.sample_rate) || !(1..=2).contains(&self.channels) {
            return Err(Error::InvalidAudio(
                "expected mono or stereo PCM at 8–48 kHz",
            ));
        }
        PcmNormalizer::new(self.sample_rate, self.channels as usize)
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
            last_partial_end: None,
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
    last_partial_end: Option<u64>,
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
        self.last_partial_end = None;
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
            self.last_partial_end = None;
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

    fn partial_audio(&mut self) -> Option<(PartialSpan, Vec<f32>)> {
        let cadence = self.mode.partials?;
        let speech_start = self.speech_start?;
        let cursor = self.real_samples - self.pending.len() as u64;
        if cursor.saturating_sub(speech_start) < cadence.window_samples
            || cursor.saturating_sub(self.last_partial_end.unwrap_or(speech_start))
                < cadence.stride_samples
        {
            return None;
        }
        let head = cursor - self.audio.len() as u64;
        let onset = speech_start.saturating_sub(VAD_LOOKBACK as u64);
        let start = cursor
            .saturating_sub(cadence.window_samples + 300 * u64::from(SAMPLE_RATE) / 1000)
            .max(onset)
            .max(head);
        let samples = self
            .audio
            .range((start - head) as usize..)
            .copied()
            .collect();
        self.last_partial_end = Some(cursor);
        Some((
            PartialSpan {
                start_sample: start,
                end_sample: cursor,
                speech_start,
                word_timestamps: self.mode.word_timestamps,
                started: std::time::Instant::now(),
            },
            samples,
        ))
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
                    durations: Vec::new(),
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
                words: Vec::new(),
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
                durations: Vec::new(),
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
    async fn a_provisional_decode_cannot_replace_the_final_window() {
        let scheduler = Scheduler::start(Limits::default(), || Ok(recognized_length)).unwrap();
        let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
        let mut turn = LiveTurn::default();
        let (output, mut events) = mpsc::channel(4);
        decoder.start_partial(
            PartialSpan {
                start_sample: 200,
                end_sample: 4200,
                speech_start: 200,
                word_timestamps: false,
                started: std::time::Instant::now(),
            },
            vec![0.1; 4000],
        );
        let Some(Decoded::Partial { segment, .. }) = decoder.completed().await.unwrap() else {
            panic!("missing partial");
        };
        assert_eq!(segment.text, "4000");
        turn.set_candidate(audio_window(8000), &mut decoder);
        turn.finish(&mut decoder, &output).await.unwrap();
        assert_final(&mut events, 8000);
    }

    #[tokio::test]
    async fn a_rejected_provisional_decode_leaves_the_final_decoder_available() {
        let scheduler = Scheduler::start(Limits::default(), || {
            Ok(|audio: &[f32]| {
                if audio.len() == 4000 {
                    return Err(Error::Rejected("Parakeet rejected this window".into()));
                }
                recognized_length(audio)
            })
        })
        .unwrap();
        let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
        decoder.start_partial(
            PartialSpan {
                start_sample: 200,
                end_sample: 4200,
                speech_start: 200,
                word_timestamps: false,
                started: std::time::Instant::now(),
            },
            vec![0.1; 4000],
        );
        assert!(decoder.completed().await.unwrap().is_none());
        let mut turn = LiveTurn::default();
        let (output, mut events) = mpsc::channel(4);
        turn.set_candidate(audio_window(8000), &mut decoder);
        turn.finish(&mut decoder, &output).await.unwrap();
        assert_final(&mut events, 8000);
    }

    #[tokio::test]
    async fn a_rejected_final_decode_leaves_the_decoder_available_for_the_next_utterance() {
        let scheduler = Scheduler::start(Limits::default(), || {
            Ok(|audio: &[f32]| {
                if audio.len() == 8000 {
                    return Err(Error::Rejected("Parakeet rejected this window".into()));
                }
                recognized_length(audio)
            })
        })
        .unwrap();
        let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
        let (output, mut events) = mpsc::channel(4);
        let mut rejected = LiveTurn::default();
        rejected.set_candidate(audio_window(8000), &mut decoder);
        assert!(matches!(
            rejected.finish(&mut decoder, &output).await,
            Err(Error::Rejected(_))
        ));
        let mut turn = LiveTurn::default();
        turn.set_candidate(audio_window(4000), &mut decoder);
        turn.finish(&mut decoder, &output).await.unwrap();
        assert_final(&mut events, 4000);
    }

    #[test]
    fn a_new_utterance_cannot_inherit_the_previous_partial_stride() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../src/vox/streaming/assets/silero_vad.onnx");
        let mut segmenter = Silero::load(&model).unwrap().segmenter().unwrap();
        let cadence = PartialCadence::from_milliseconds(250, 1_000).unwrap();
        segmenter.mode.conversation_events = true;
        segmenter.mode.partials = Some(cadence);
        let mut events = Vec::new();
        let second_onset = 10_000;
        segmenter.last_partial_end = Some(8_000);
        segmenter.vad_boundary(true, second_onset, &mut events);
        segmenter.real_samples = second_onset + cadence.stride_samples - 1;
        segmenter.retain_audio(&vec![0.1; cadence.stride_samples as usize - 1]);
        assert!(segmenter.partial_audio().is_none());
        segmenter.real_samples += 1;
        segmenter.retain_audio(&[0.1]);
        let (partial, audio) = segmenter.partial_audio().unwrap();
        assert_eq!(partial.speech_start, second_onset);
        assert_eq!(partial.end_sample, segmenter.real_samples);
        assert_eq!(audio.len(), 8_800);
    }

    #[tokio::test]
    async fn streaming_final_uses_worker_alignment_without_an_extra_decode() {
        let scheduler = Scheduler::start(Limits::default(), || {
            Ok(|_: &[f32]| {
                Ok(Recognition {
                    text: "nice work".into(),
                    tokens: vec!["nice".into(), " work".into()],
                    offsets: vec![640, 3200],
                    durations: vec![1600, 2400],
                })
            })
        })
        .unwrap();
        let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
        let mut turn = LiveTurn {
            word_timestamps: true,
            ..LiveTurn::default()
        };
        let (output, mut events) = mpsc::channel(4);
        turn.set_candidate(audio_window(8_000), &mut decoder);
        turn.finish(&mut decoder, &output).await.unwrap();
        let Some(LiveEvent::Transcript(segment)) = events.recv().await else {
            panic!("missing final");
        };
        assert_eq!(segment.text, "nice work");
        assert_eq!(
            segment
                .words
                .iter()
                .map(|word| (word.text.as_str(), word.start_sample, word.end_sample))
                .collect::<Vec<_>>(),
            [("nice", 840, 2440), ("work", 3400, 5800)]
        );
        assert!(matches!(
            events.try_recv(),
            Ok(LiveEvent::UtteranceCompleted { end_sample: 8200 })
        ));
        assert!(events.try_recv().is_err());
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
                    words: Vec::new(),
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
                    offsets: vec![SAMPLE_RATE],
                    durations: vec![SAMPLE_RATE / 2],
                })
            })
        })
        .unwrap();
        let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
        let mut turn = LiveTurn {
            word_timestamps: true,
            ..LiveTurn::default()
        };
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
        assert_eq!(recognized.recognition.offsets, [SAMPLE_RATE]);
        turn.accept_decode(recognized);
        assert!(events.try_recv().is_err());
        turn.finish(&mut decoder, &output).await.unwrap();
        let LiveEvent::Transcript(segment) = events.try_recv().unwrap() else {
            panic!("expected final transcript")
        };
        assert_eq!(segment.start_sample, 200);
        assert_eq!(segment.end_sample, 200 + 5 * rate);
        assert_eq!(
            segment.words,
            [crate::TranscriptWord {
                text: "41600".into(),
                start_sample: 200 + rate,
                end_sample: 200 + 39 * rate / 10,
            }]
        );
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
            durations: Vec::new(),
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
                words: Vec::new(),
            })
        );
        assert_eq!(
            events.try_recv().unwrap(),
            LiveEvent::UtteranceCompleted { end_sample }
        );
        assert!(events.try_recv().is_err());
    }
}
