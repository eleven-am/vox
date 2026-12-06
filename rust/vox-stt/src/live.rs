use std::{collections::VecDeque, future::Future, path::Path, pin::Pin};

use sherpa_onnx::{LinearResampler, SileroVadModelConfig, VadModelConfig, VoiceActivityDetector};
use tokio::{
    runtime::Handle,
    sync::mpsc,
    task::{AbortHandle, JoinHandle},
};

use crate::{parakeet::Recognition, scheduler::Admission, Error, Result, TranscriptSegment};
use crate::stitch::{Stitcher, Window, OVERLAP_SAMPLES};
use crate::{MAX_WINDOW_SAMPLES, SAMPLE_RATE};
use vox_runtime::cuda::checked_asset;

#[cfg(feature = "turn-replay")]
use crate::turn_replay::{PauseTrace, ReplayTurn, AUDIO_LIMIT};

const VAD_FRAME: usize = 512;
const VAD_CONTEXT_SAMPLES: usize = 64;
const INPUT_FRAMES: usize = 4;
const OUTPUT_SEGMENTS: usize = 4;
const MAX_PACKET_MS: usize = 200;
const DECODE_SILENCE_SECONDS: f32 = 0.4;
const TURN_SILENCE_SAMPLES: u64 = SAMPLE_RATE as u64 * 8 / 10;
const MIN_SPEECH_SECONDS: f32 = 0.096;
const ONSET_LOOKAHEAD_SAMPLES: u64 = 5 * VAD_FRAME as u64;
const VAD_LOOKBACK: usize = 4 * VAD_FRAME + (SAMPLE_RATE as f32 * MIN_SPEECH_SECONDS) as usize;
const MAX_ACTIVE_SAMPLES: usize = MAX_WINDOW_SAMPLES - VAD_LOOKBACK - OVERLAP_SAMPLES;
const MAX_TURN_TAIL: u64 =
    (MAX_WINDOW_SAMPLES - VAD_LOOKBACK) as u64 - TURN_SILENCE_SAMPLES - ONSET_LOOKAHEAD_SAMPLES;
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

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LiveEvent {
    Transcript(TranscriptSegment),
    UtteranceCompleted { end_sample: u64 },
}

impl LiveSession {
    pub(crate) fn new(admission: Admission, silero: &Silero, format: LiveFormat) -> Result<Self> {
        Self::start(
            admission,
            silero,
            format,
            #[cfg(feature = "turn-replay")]
            None,
        )
    }

    #[cfg(feature = "turn-replay")]
    pub(crate) fn with_replay(
        admission: Admission,
        silero: &Silero,
        format: LiveFormat,
        replay: ReplayTurn,
    ) -> Result<Self> {
        Self::start(admission, silero, format, Some(replay))
    }

    fn start(
        admission: Admission,
        silero: &Silero,
        format: LiveFormat,
        #[cfg(feature = "turn-replay")] replay: Option<ReplayTurn>,
    ) -> Result<Self> {
        let runtime = Handle::try_current()
            .map_err(|_| Error::Configuration("live STT needs a Tokio runtime"))?;
        let audio = LiveAudio::new(format)?;
        let (samples, frames) = mpsc::channel(INPUT_FRAMES);
        let (transcripts, segments) = mpsc::channel(OUTPUT_SEGMENTS);
        let silero = silero.clone();
        let worker = runtime.spawn(run(
            admission,
            audio,
            silero,
            frames,
            transcripts,
            #[cfg(feature = "turn-replay")]
            replay,
        ));
        Ok(Self {
            input: LiveInput {
                samples,
                abort: Some(worker.abort_handle()),
                format,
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
}

impl LiveInput {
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
    #[cfg(feature = "turn-replay")] replay: Option<ReplayTurn>,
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
            #[cfg(feature = "turn-replay")]
            replay,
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
    #[cfg(feature = "turn-replay")] replay: Option<ReplayTurn>,
) -> Result<()> {
    let slot = admission.hold_slot();
    let mut processor = tokio::task::spawn_blocking(move || {
        let _slot = slot;
        let segmenter = silero.segmenter()?;
        #[cfg(feature = "turn-replay")]
        let segmenter = Segmenter {
            replay,
            ..segmenter
        };
        Ok::<_, Error>(LiveProcessor { audio, segmenter })
    })
    .await
    .map_err(live_cpu_error)??;
    let cpu_slot = admission.hold_slot();
    let mut decoder = LiveDecoder::new(admission);
    let mut turn = LiveTurn::default();
    loop {
        let frame = tokio::select! {
            biased;
            result = decoder.completed() => {
                turn.accept_decode(result?);
                turn.start_candidate(&mut decoder);
                continue;
            }
            frame = frames.recv() => frame.ok_or(Error::Cancelled)?,
        };
        let end = matches!(frame, Input::End);
        let slot = cpu_slot.clone();
        let processed = tokio::task::spawn_blocking(move || {
            let _slot = slot;
            processor.accept(frame)
        })
        .await
        .map_err(live_cpu_error)??;
        processor = processed.processor;
        for event in processed.events {
            match event {
                SegmenterEvent::Candidate(window) => turn.set_candidate(window, &mut decoder),
                SegmenterEvent::Resumed => turn.resume(&mut decoder),
                SegmenterEvent::Rollover(window) => {
                    turn.rollover(window, &mut decoder, &transcripts).await?;
                }
                SegmenterEvent::Ended => turn.finish(&mut decoder, &transcripts).await?,
            }
        }
        if end {
            return Ok(());
        }
        turn.start_candidate(&mut decoder);
    }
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
}

impl LiveProcessor {
    fn accept(mut self, packet: Input) -> Result<ProcessedInput> {
        let (samples, end) = match packet {
            Input::Pcm(pcm) => (self.audio.normalize(&pcm, false), false),
            Input::End => (self.audio.normalize(&[], true), true),
        };
        let events = self.segmenter.accept(samples, end)?;
        Ok(ProcessedInput {
            processor: self,
            events,
        })
    }
}

#[derive(Default)]
struct LiveTurn {
    candidate: Option<Candidate>,
    stitched: Option<StitchedTurn>,
}

enum Candidate {
    Pending(AudioWindow),
    Recognized(RecognizedWindow),
}

struct StitchedTurn {
    stitcher: Stitcher,
    end_sample: u64,
}

impl LiveTurn {
    fn set_candidate(&mut self, window: AudioWindow, decoder: &mut LiveDecoder) {
        decoder.discard_result();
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

    fn accept_decode(&mut self, window: Option<RecognizedWindow>) {
        if let Some(window) = window {
            self.candidate = Some(Candidate::Recognized(window));
        }
    }

    fn resume(&mut self, decoder: &mut LiveDecoder) {
        self.candidate = None;
        decoder.discard_result();
    }

    async fn rollover(
        &mut self,
        window: AudioWindow,
        decoder: &mut LiveDecoder,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) -> Result<()> {
        self.set_candidate(window, decoder);
        let recognized = self.take_recognized(decoder).await?.ok_or(Error::Closed)?;
        self.append_window(recognized, transcripts).await
    }

    async fn append_window(
        &mut self,
        window: RecognizedWindow,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) -> Result<()> {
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
        if let Some(window) = self.take_recognized(decoder).await? {
            if self.stitched.is_some() {
                self.append_window(window, transcripts).await?;
            } else {
                let RecognizedWindow {
                    recognition,
                    start_sample,
                    end_sample,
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
            self.accept_decode(decoder.completed().await?);
            self.start_candidate(decoder);
        }
        match self.candidate.take() {
            Some(Candidate::Recognized(window)) => Ok(Some(window)),
            None => Ok(None),
            Some(Candidate::Pending(_)) => Err(Error::Closed),
        }
    }
}

type DecodeFuture = Pin<Box<dyn Future<Output = (Admission, Result<Recognition>)> + Send>>;

enum LiveDecoder {
    Idle(Admission),
    Running(InFlightDecode),
    Failed,
}

struct InFlightDecode {
    span: Option<DecodeSpan>,
    work: DecodeFuture,
}

#[derive(Clone, Copy)]
struct DecodeSpan {
    start_sample: u64,
    end_sample: u64,
}

struct RecognizedWindow {
    start_sample: u64,
    end_sample: u64,
    recognition: Recognition,
}

impl LiveDecoder {
    fn new(admission: Admission) -> Self {
        Self::Idle(admission)
    }

    fn is_running(&self) -> bool {
        matches!(self, Self::Running(_))
    }

    fn start(&mut self, window: AudioWindow) {
        let Self::Idle(mut admission) = std::mem::replace(self, Self::Failed) else {
            unreachable!("a new decode requires an idle admission");
        };
        let span = Some(DecodeSpan {
            start_sample: window.start_sample,
            end_sample: window.end_sample(),
        });
        *self = Self::Running(InFlightDecode {
            span,
            work: Box::pin(async move {
                #[cfg(not(feature = "turn-replay"))]
                let result = admission.decode(window.samples).await;
                #[cfg(feature = "turn-replay")]
                let result = admission.decode_replay(window.samples, window.trace).await;
                (admission, result)
            }),
        });
    }

    fn discard_result(&mut self) {
        if let Self::Running(running) = self {
            running.span = None;
        }
    }

    async fn completed(&mut self) -> Result<Option<RecognizedWindow>> {
        let running = match self {
            Self::Idle(_) => return std::future::pending().await,
            Self::Running(running) => running,
            Self::Failed => return Err(Error::Closed),
        };
        let (admission, result) = running.work.as_mut().await;
        let span = running.span;
        *self = if result.is_ok() {
            Self::Idle(admission)
        } else {
            Self::Failed
        };
        let recognition = result?;
        Ok(span.map(|span| RecognizedWindow {
            start_sample: span.start_sample,
            end_sample: span.end_sample,
            recognition,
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
                min_silence_duration: DECODE_SILENCE_SECONDS,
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
            active_samples: 0,
            audio: VecDeque::with_capacity(LIVE_AUDIO_CAPACITY),
            tail_start: None,
            pause_from: None,
            rollover_end: None,
            #[cfg(feature = "turn-replay")]
            replay: None,
        })
    }
}

struct Segmenter {
    detector: VoiceActivityDetector,
    pending: Vec<f32>,
    real_samples: u64,
    active_samples: usize,
    audio: VecDeque<f32>,
    tail_start: Option<u64>,
    pause_from: Option<u64>,
    rollover_end: Option<u64>,
    #[cfg(feature = "turn-replay")]
    replay: Option<ReplayTurn>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Boundary {
    Silence,
    Window,
}

struct AudioWindow {
    start_sample: u64,
    samples: Vec<f32>,
    #[cfg(feature = "turn-replay")]
    trace: Option<PauseTrace>,
}

impl AudioWindow {
    fn end_sample(&self) -> u64 {
        self.start_sample + self.samples.len() as u64
    }
}

enum SegmenterEvent {
    Candidate(AudioWindow),
    Resumed,
    Rollover(AudioWindow),
    Ended,
}

impl Segmenter {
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
            if let Some(replay) = &mut self.replay {
                replay.check_end_of_input()?;
            }
            self.retain_audio(&pending);
            pending.resize(VAD_FRAME, 0.0);
            self.detector.accept_waveform(&pending);
            self.detector.accept_waveform(&[0.0; VAD_CONTEXT_SAMPLES]);
            self.detector.flush();
            self.drain(&mut events, Boundary::Silence, self.real_samples, true)?;
            pending.clear();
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
        let boundary = if self.detector.detected() {
            if self.pause_from.take().is_some() {
                #[cfg(feature = "turn-replay")]
                if let Some(replay) = &mut self.replay {
                    replay.resume();
                }
                events.push(SegmenterEvent::Resumed);
            }
            self.active_samples += VAD_FRAME;
            let tail_full = self
                .tail_start
                .is_some_and(|start| tail_needs_rollover(start, cursor));
            if tail_full || self.active_samples >= MAX_ACTIVE_SAMPLES {
                self.detector.flush();
                self.active_samples = 0;
                Boundary::Window
            } else {
                Boundary::Silence
            }
        } else {
            self.active_samples = 0;
            if self.pause_from.is_none() {
                self.pause_from = self.rollover_end;
            }
            Boundary::Silence
        };
        self.drain(events, boundary, cursor, false)?;
        self.finish_silent_turn(cursor, events)?;
        Ok(())
    }

    fn finish_silent_turn(&mut self, cursor: u64, events: &mut Vec<SegmenterEvent>) -> Result<()> {
        let Some(end) = self.pause_from.filter(|end| can_finish_pause(*end, cursor)) else {
            return Ok(());
        };
        #[cfg(feature = "turn-replay")]
        if let Some(replay) = &mut self.replay {
            if !replay.allows_finish(cursor.saturating_sub(end))? {
                return Ok(());
            }
            replay.resume();
        }
        let _ = end;
        self.tail_start = None;
        self.pause_from = None;
        self.rollover_end = None;
        events.push(SegmenterEvent::Ended);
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
                .map_err(|_| Error::Model("Silero produced a negative offset".into()))?;
            let end = (start + segment.n().max(0) as u64).min(cursor);
            if end <= start
                || self
                    .rollover_end
                    .is_some_and(|rollover_end| end <= rollover_end)
            {
                continue;
            }
            let start_sample = *self.tail_start.get_or_insert(start);
            let window = self.window(start_sample, end, cursor)?;
            #[cfg(feature = "turn-replay")]
            let window = self.score_replay(window, boundary, eof, cursor)?;
            let _ = eof;
            match boundary {
                Boundary::Silence => {
                    self.rollover_end = None;
                    self.pause_from = Some(end);
                    events.push(SegmenterEvent::Candidate(window));
                }
                Boundary::Window => {
                    self.tail_start = Some(end.saturating_sub(OVERLAP_SAMPLES as u64));
                    self.rollover_end = Some(end);
                    self.pause_from = Some(end);
                    events.push(SegmenterEvent::Rollover(window));
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "turn-replay")]
    fn score_replay(
        &mut self,
        mut window: AudioWindow,
        boundary: Boundary,
        eof: bool,
        cursor: u64,
    ) -> Result<AudioWindow> {
        let Some(replay) = &mut self.replay else {
            return Ok(window);
        };
        if boundary == Boundary::Window {
            return Err(Error::InvalidAudio("turn replay exceeded the single decode window"));
        }
        if !eof {
            let samples = (cursor - window.start_sample).min(AUDIO_LIMIT);
            let start = self.audio.len() - samples as usize;
            let snapshot: Vec<_> = self.audio.range(start..).copied().collect();
            window.trace = Some(replay.score(snapshot)?);
        }
        Ok(window)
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
        let range = (start_sample - head) as usize..(end_sample - head) as usize;
        Ok(AudioWindow {
            start_sample,
            samples: self.audio.range(range).copied().collect(),
            #[cfg(feature = "turn-replay")]
            trace: None,
        })
    }
}

fn can_finish_pause(speech_end: u64, cursor: u64) -> bool {
    cursor.saturating_sub(speech_end) >= TURN_SILENCE_SAMPLES + ONSET_LOOKAHEAD_SAMPLES
}

fn tail_needs_rollover(start: u64, cursor: u64) -> bool {
    cursor.saturating_sub(start) >= MAX_TURN_TAIL
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use tokio::sync::Semaphore;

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
    fn pause_uses_audio_clock_and_leaves_room_to_detect_resumption() {
        let end = SAMPLE_RATE as u64;
        assert!(!can_finish_pause(end, end + TURN_SILENCE_SAMPLES - 1));
        assert!(!can_finish_pause(end, end + TURN_SILENCE_SAMPLES));
        assert!(can_finish_pause(
            end,
            end + TURN_SILENCE_SAMPLES + ONSET_LOOKAHEAD_SAMPLES
        ));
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
    }

    #[test]
    fn silence_after_a_forced_rollover_completes_the_turn_without_new_audio() {
        let silero_model = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../src/vox/streaming/assets/silero_vad.onnx");
        let mut segmenter = Silero::load(&silero_model).unwrap().segmenter().unwrap();
        let end = VAD_FRAME as u64;
        segmenter.real_samples = end;
        segmenter.tail_start = Some(0);
        segmenter.rollover_end = Some(end);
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
        turn.accept_decode(decoder.completed().await.unwrap());
        assert!(events.try_recv().is_err());

        turn.finish(&mut decoder, &output).await.unwrap();
        assert_final(&mut events, 8_000);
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
        let gate = Arc::new(Semaphore::new(0));
        let (entered, mut windows) = mpsc::unbounded_channel();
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
        assert!(matches!(turn.candidate, Some(Candidate::Pending(_))));
        gate.add_permits(2);

        tokio::time::timeout(std::time::Duration::from_secs(2), turn.finish(&mut decoder, &output))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(windows.try_recv().unwrap(), 20_000);
        assert!(windows.try_recv().is_err());
        assert_final(&mut events, 20_000);
    }

    fn audio_window(samples: usize) -> AudioWindow {
        AudioWindow {
            start_sample: 200,
            samples: vec![0.1; samples],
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
