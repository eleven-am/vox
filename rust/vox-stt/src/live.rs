use std::path::Path;

use sherpa_onnx::{LinearResampler, SileroVadModelConfig, VadModelConfig, VoiceActivityDetector};
use tokio::{
    runtime::Handle,
    sync::mpsc,
    task::{AbortHandle, JoinHandle},
};

use crate::stitch::{Stitcher, Window, OVERLAP_SAMPLES};
use crate::{scheduler::Admission, Error, Result, TranscriptSegment};
use crate::{MAX_WINDOW_SAMPLES, SAMPLE_RATE};
use vox_runtime::cuda::checked_asset;

const VAD_FRAME: usize = 512;
const INPUT_FRAMES: usize = 4;
const OUTPUT_SEGMENTS: usize = 4;
const MAX_PACKET_MS: usize = 200;
const MIN_SILENCE_SECONDS: f32 = 0.4;
const MIN_SPEECH_SECONDS: f32 = 0.096;
const VAD_LOOKBACK: usize = 4 * VAD_FRAME + (SAMPLE_RATE as f32 * MIN_SPEECH_SECONDS) as usize;
const MAX_ACTIVE_SAMPLES: usize = MAX_WINDOW_SAMPLES - VAD_LOOKBACK - OVERLAP_SAMPLES;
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
        let runtime = Handle::try_current()
            .map_err(|_| Error::Configuration("live STT needs a Tokio runtime"))?;
        let audio = LiveAudio::new(format)?;
        let (samples, frames) = mpsc::channel(INPUT_FRAMES);
        let (transcripts, segments) = mpsc::channel(OUTPUT_SEGMENTS);
        let silero = silero.clone();
        let worker = runtime.spawn(run(admission, audio, silero, frames, transcripts));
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
) -> Result<()> {
    let mut closed = admission.closed();
    tokio::select! {
        biased;
        result = run_live(admission, audio, silero, frames, transcripts) => result,
        _ = closed.wait_for(|closed| *closed) => Err(Error::Closed),
    }
}

async fn run_live(
    mut admission: Admission,
    audio: LiveAudio,
    silero: Silero,
    mut frames: mpsc::Receiver<Input>,
    transcripts: mpsc::Sender<LiveEvent>,
) -> Result<()> {
    let slot = admission.hold_slot();
    let mut processor = tokio::task::spawn_blocking(move || {
        let _slot = slot;
        Ok::<_, Error>(LiveProcessor {
            audio,
            segmenter: silero.segmenter()?,
        })
    })
    .await
    .map_err(live_cpu_error)??;
    let mut turn = LiveTurn::default();
    while let Some(frame) = frames.recv().await {
        let end = matches!(frame, Input::End);
        let slot = admission.hold_slot();
        let processed = tokio::task::spawn_blocking(move || {
            let _slot = slot;
            processor.accept(frame)
        })
        .await
        .map_err(live_cpu_error)??;
        processor = processed.processor;
        for event in processed.events {
            match event {
                SegmenterEvent::Speech(speech) => {
                    turn.transcribe(&mut admission, &transcripts, speech)
                        .await?;
                }
                SegmenterEvent::Ended => turn.finish(&transcripts).await?,
            }
        }
        if end {
            turn.finish(&transcripts).await?;
            return Ok(());
        }
    }
    Err(Error::Cancelled)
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
    open: Option<OpenUtterance>,
}

struct OpenUtterance {
    stitcher: Stitcher,
    end_sample: u64,
}

impl LiveTurn {
    async fn transcribe(
        &mut self,
        admission: &mut Admission,
        transcripts: &mpsc::Sender<LiveEvent>,
        speech: Speech,
    ) -> Result<()> {
        if self.open.is_some() && !speech.continues {
            self.finish(transcripts).await?;
        }
        let Speech {
            start_sample,
            samples,
            boundary,
            ..
        } = speech;
        let end_sample = start_sample + samples.len() as u64;
        let recognition = admission.decode(samples).await?;
        if self.open.is_none() && boundary == Boundary::Silence {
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
        let open = self.open.get_or_insert_with(|| OpenUtterance {
            stitcher: Stitcher::starting_at(start_sample),
            end_sample,
        });
        open.end_sample = end_sample;
        if let Some(segment) = open.stitcher.push(Window::from_recognition(
            recognition,
            start_sample,
            end_sample,
        ))? {
            emit(transcripts, LiveEvent::Transcript(segment)).await?;
        }
        if boundary == Boundary::Silence {
            self.finish(transcripts).await?;
        }
        Ok(())
    }

    async fn finish(&mut self, transcripts: &mpsc::Sender<LiveEvent>) -> Result<()> {
        if let Some(open) = self.open.take() {
            if let Some(segment) = open.stitcher.finish() {
                emit(transcripts, LiveEvent::Transcript(segment)).await?;
            }
            emit(
                transcripts,
                LiveEvent::UtteranceCompleted {
                    end_sample: open.end_sample,
                },
            )
            .await?;
        }
        Ok(())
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
                min_silence_duration: MIN_SILENCE_SECONDS,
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
            carry: None,
        })
    }
}

struct Segmenter {
    detector: VoiceActivityDetector,
    pending: Vec<f32>,
    real_samples: u64,
    active_samples: usize,
    carry: Option<(u64, Vec<f32>)>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Boundary {
    Silence,
    Window,
}

struct Speech {
    start_sample: u64,
    samples: Vec<f32>,
    continues: bool,
    boundary: Boundary,
}

enum SegmenterEvent {
    Speech(Speech),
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
            self.detector.accept_waveform(frame);
            self.active_samples = if self.detector.detected() {
                self.active_samples + VAD_FRAME
            } else {
                0
            };
            let boundary = if self.active_samples >= MAX_ACTIVE_SAMPLES {
                self.detector.flush();
                self.active_samples = 0;
                Boundary::Window
            } else {
                Boundary::Silence
            };
            self.drain(&mut events, boundary)?;
            let cursor = next_frame_start + ((index + 1) * VAD_FRAME) as u64;
            if !self.detector.detected()
                && self.carry.as_ref().is_some_and(|(point, _)| {
                    cursor.saturating_sub(*point)
                        >= (SAMPLE_RATE as f32 * MIN_SILENCE_SECONDS) as u64
                })
            {
                self.carry = None;
                events.push(SegmenterEvent::Ended);
            }
        }
        pending.drain(..processed);
        if end {
            pending.resize(VAD_FRAME, 0.0);
            self.detector.accept_waveform(&pending);
            self.detector.flush();
            self.drain(&mut events, Boundary::Silence)?;
            pending.clear();
        }
        self.pending = pending;
        Ok(events)
    }

    fn drain(&mut self, events: &mut Vec<SegmenterEvent>, boundary: Boundary) -> Result<()> {
        while let Some(segment) = self.detector.front() {
            if segment.n() <= 0 {
                self.detector.pop();
                continue;
            }
            let mut start_sample = u64::try_from(segment.start())
                .map_err(|_| Error::Model("Silero produced a negative offset".into()))?;
            let samples = segment.samples();
            let usable = self.real_samples.saturating_sub(start_sample);
            let length = usize::try_from(usable)
                .unwrap_or(usize::MAX)
                .min(samples.len());
            let mut continues = false;
            let mut samples = samples[..length].to_vec();
            if let Some((carry_end, mut overlap)) = self.carry.take() {
                if start_sample == carry_end {
                    start_sample -= overlap.len() as u64;
                    overlap.append(&mut samples);
                    samples = overlap;
                    continues = true;
                }
            }
            if samples.len() > MAX_WINDOW_SAMPLES {
                return Err(Error::Model("Silero exceeded the live window bound".into()));
            }
            if boundary == Boundary::Window {
                let keep_from = samples.len().saturating_sub(OVERLAP_SAMPLES);
                self.carry = Some((
                    start_sample + samples.len() as u64,
                    samples[keep_from..].to_vec(),
                ));
            }
            if !samples.is_empty() {
                events.push(SegmenterEvent::Speech(Speech {
                    start_sample,
                    samples,
                    continues,
                    boundary,
                }));
            }
            self.detector.pop();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        parakeet::Recognition,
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
        let mut admission = scheduler.admit(Work::Live).unwrap();
        let (output, mut events) = mpsc::channel(4);
        let mut turn = LiveTurn::default();
        turn.transcribe(
            &mut admission,
            &output,
            Speech {
                start_sample: 200,
                samples: vec![0.1; 16_000],
                continues: false,
                boundary: Boundary::Window,
            },
        )
        .await
        .unwrap();
        assert!(events.try_recv().is_err());
        turn.finish(&output).await.unwrap();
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
}
