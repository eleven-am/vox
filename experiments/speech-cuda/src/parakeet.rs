use crate::final_compare::{read_pass_count, FinalCorpus, FinalDecode};
use crate::probe::{self, CudaRun};
use crate::replay::{self, PartialWork, ReplayStream, SAMPLE_RATE};
use sherpa_onnx::{
    OfflineRecognizer, OfflineRecognizerConfig, OfflineRecognizerResult,
    OfflineTransducerModelConfig, Wave,
};
use std::{path::Path, time::Instant};

const EXPECTED: &str =
    "ask not what your country can do for you ask what you can do for your country";
const STAGES: &[&str] = &["encoder", "decoder", "joiner"];
const OPENING_FIRST_MS: usize = 500;
const OPENING_RETRY_MS: usize = 850;
const RETRY_SPEECH_WINDOW_MS: usize = 160;
const RETRY_SPEECH_MIN_MS: usize = 60;

pub fn run(directory: &Path) -> Result<(), String> {
    let cuda = CudaRun::new(1664)?;
    let wave = Wave::read(&probe::model_file(directory, "speech.wav")?)
        .ok_or("could not read Parakeet fixture WAV")?;
    if wave.sample_rate() != SAMPLE_RATE || wave.samples().is_empty() {
        return Err("Parakeet fixture must contain audio at 16 kHz".into());
    }
    let duration = wave.samples().len() as f64 / f64::from(SAMPLE_RATE);

    let mut config = parakeet_config(directory)?;
    config.model_config.provider = Some(cuda.provider(false)?);
    let (recognition, measurement) = probe::measure(
        || load(&config),
        |engine| transcribe(engine, &wave),
        |result| validate_result(result, duration),
    )?;
    measurement.report(duration);
    println!("transcript={}", recognition.text.trim());
    println!(
        "token_timestamps={:?}",
        recognition.timestamps.unwrap_or_default()
    );

    config.model_config.provider = Some(cuda.provider(true)?);
    {
        let engine = load(&config)?;
        validate_result(&transcribe(&engine, &wave)?, duration)?;
    }
    cuda.verify(STAGES)
}

fn parakeet_config(directory: &Path) -> Result<OfflineRecognizerConfig, String> {
    let mut config = OfflineRecognizerConfig::default();
    config.model_config.transducer = OfflineTransducerModelConfig {
        encoder: Some(probe::model_file(directory, "encoder.onnx")?),
        decoder: Some(probe::model_file(directory, "decoder.onnx")?),
        joiner: Some(probe::model_file(directory, "joiner.onnx")?),
    };
    config.model_config.tokens = Some(probe::model_file(directory, "tokens.txt")?);
    config.model_config.model_type = Some("nemo_transducer".into());
    config.model_config.num_threads = 2;
    Ok(config)
}

fn load(config: &OfflineRecognizerConfig) -> Result<OfflineRecognizer, String> {
    OfflineRecognizer::create(config).ok_or_else(|| "could not load Parakeet".into())
}

fn transcribe(engine: &OfflineRecognizer, wave: &Wave) -> Result<OfflineRecognizerResult, String> {
    infer(engine, wave.samples())
}

fn infer(engine: &OfflineRecognizer, samples: &[f32]) -> Result<OfflineRecognizerResult, String> {
    let stream = engine.create_stream();
    stream.accept_waveform(SAMPLE_RATE, samples);
    engine.decode(&stream);
    stream
        .get_result()
        .ok_or_else(|| "Parakeet returned no result".into())
}

pub fn run_replay(directory: &Path, fixtures: &Path) -> Result<(), String> {
    let clips = replay::load_clips(fixtures)?;
    let cuda = CudaRun::new(1664)?;
    let mut config = parakeet_config(directory)?;
    config.model_config.provider = Some(cuda.provider(false)?);
    {
        let engine = load(&config)?;
        replay::measure("parakeet-1500", &clips, || {
            RollingWindow::new(&engine, PartialCadence::CURRENT)
        })?;
        replay::measure("parakeet-320", &clips, || {
            RollingWindow::new(&engine, PartialCadence::SHORT)
        })?;
        replay::measure("parakeet-500-850", &clips, || {
            RollingWindow::new(&engine, PartialCadence::OPENING)
        })?;
    }

    config.model_config.provider = Some(cuda.provider(true)?);
    {
        let engine = load(&config)?;
        infer(&engine, &clips[0].samples)?;
    }
    cuda.verify(STAGES)
}

pub fn run_final(directory: &Path, fixtures: &Path, corpus: FinalCorpus) -> Result<(), String> {
    let cuda = CudaRun::new(1664)?;
    let clips = corpus.load(fixtures)?;
    let pass_count = read_pass_count(fixtures)?;
    let mut config = parakeet_config(directory)?;
    config.model_config.provider = Some(cuda.provider(false)?);
    {
        let engine = load(&config)?;
        measure_final(&clips, &engine, pass_count)?;
    }

    config.model_config.provider = Some(cuda.provider(true)?);
    {
        let engine = load(&config)?;
        infer(&engine, clips[0].wave.samples())?;
    }
    cuda.verify(STAGES)
}

fn measure_final(
    clips: &[replay::FixtureAudio],
    engine: &OfflineRecognizer,
    pass_count: usize,
) -> Result<(), String> {
    infer(engine, clips[0].wave.samples())?;
    for pass in 1..=pass_count {
        for clip in clips {
            let samples = clip.wave.samples();
            let start = Instant::now();
            let transcript = infer(engine, samples)?.text;
            let decode_ms = start.elapsed().as_secs_f64() * 1000.0;
            let result = FinalDecode {
                id: clip.id.clone(),
                pass,
                samples: samples.len(),
                decode_ms,
                text: transcript,
            };
            let payload = serde_json::to_string(&result).map_err(|error| error.to_string())?;
            println!("final_decode={payload}");
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct PartialCadence {
    initial_ms: usize,
    stride_ms: usize,
    opening_retry: bool,
}

impl PartialCadence {
    const CURRENT: Self = Self {
        initial_ms: 1500,
        stride_ms: 700,
        opening_retry: false,
    };
    const SHORT: Self = Self {
        initial_ms: 320,
        stride_ms: 160,
        opening_retry: false,
    };
    const OPENING: Self = Self {
        initial_ms: OPENING_FIRST_MS,
        opening_retry: true,
        ..Self::CURRENT
    };
}

struct PartialSchedule {
    cadence: PartialCadence,
    next_scan_ms: usize,
    retry_pending: bool,
    peak_rms: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PartialScan {
    Scheduled,
    OpeningRetry,
}

impl PartialSchedule {
    fn new(cadence: PartialCadence) -> Self {
        Self {
            cadence,
            next_scan_ms: cadence.initial_ms,
            retry_pending: false,
            peak_rms: 0.0,
        }
    }

    fn next_scan(
        &mut self,
        elapsed_ms: usize,
        audio: &[f32],
        frame: &[f32],
    ) -> Option<PartialScan> {
        if self.cadence.opening_retry {
            self.peak_rms = self.peak_rms.max(replay::root_mean_square(frame));
            if self.retry_pending && elapsed_ms >= OPENING_RETRY_MS {
                self.retry_pending = false;
                if self.has_recent_speech(audio) {
                    return Some(PartialScan::OpeningRetry);
                }
            }
        }
        (elapsed_ms >= self.next_scan_ms).then_some(PartialScan::Scheduled)
    }

    fn decoded(&mut self, elapsed_ms: usize, words: usize) {
        if self.cadence.opening_retry && self.next_scan_ms == OPENING_FIRST_MS {
            self.retry_pending = words < 2;
        }
        self.next_scan_ms = elapsed_ms + self.cadence.stride_ms;
    }

    fn has_recent_speech(&self, audio: &[f32]) -> bool {
        let tail_length = replay::samples_for_ms(RETRY_SPEECH_WINDOW_MS);
        let tail = &audio[audio.len().saturating_sub(tail_length)..];
        let threshold = (self.peak_rms * 0.25).clamp(0.0001, 0.01);
        let active_samples: usize = tail
            .chunks(replay::FRAME_SAMPLES)
            .filter(|frame| replay::root_mean_square(frame) >= threshold)
            .map(<[f32]>::len)
            .sum();
        active_samples >= replay::samples_for_ms(RETRY_SPEECH_MIN_MS)
    }
}

struct RollingWindow<'a> {
    engine: &'a OfflineRecognizer,
    schedule: PartialSchedule,
    leading_word: Option<String>,
    work: PartialWork,
    preroll: Vec<f32>,
}

impl<'a> RollingWindow<'a> {
    fn new(engine: &'a OfflineRecognizer, cadence: PartialCadence) -> Self {
        Self {
            engine,
            schedule: PartialSchedule::new(cadence),
            leading_word: None,
            work: PartialWork::default(),
            preroll: Vec::new(),
        }
    }
}

impl ReplayStream for RollingWindow<'_> {
    fn set_preroll(&mut self, audio: &[f32]) {
        if self.schedule.cadence.opening_retry {
            self.preroll.extend_from_slice(audio);
        }
    }

    fn update(&mut self, audio: &[f32], frame: &[f32]) -> Result<Option<String>, String> {
        let elapsed_ms = audio.len() * 1000 / SAMPLE_RATE as usize;
        let Some(scan) = self.schedule.next_scan(elapsed_ms, audio, frame) else {
            return Ok(None);
        };
        let start = replay::samples_for_ms(elapsed_ms.saturating_sub(1800));
        let context_samples = replay::samples_for_ms(1800).saturating_sub(audio.len());
        let preroll_start = self.preroll.len().saturating_sub(context_samples);
        let prefix = &self.preroll[preroll_start..];
        let mut window = Vec::new();
        let samples = if prefix.is_empty() {
            &audio[start..]
        } else {
            window.reserve(prefix.len() + audio.len());
            window.extend_from_slice(prefix);
            window.extend_from_slice(audio);
            &window
        };
        let hypothesis = infer(self.engine, samples)?;
        self.work.decoded_audio_ms += samples.len() * 1000 / SAMPLE_RATE as usize;
        self.work.retry_count += usize::from(scan == PartialScan::OpeningRetry);
        let words = replay::words(&hypothesis.text);
        self.schedule.decoded(elapsed_ms, words.len());
        if start == 0 {
            self.leading_word = words.into_iter().next();
        }
        Ok(Some(self.leading_word.clone().unwrap_or_default()))
    }

    fn finish(&mut self, audio: &[f32]) -> Result<String, String> {
        Ok(infer(self.engine, audio)?.text)
    }

    fn partial_work(&self) -> Option<PartialWork> {
        Some(self.work)
    }
}

fn validate_result(result: &OfflineRecognizerResult, audio_seconds: f64) -> Result<(), String> {
    if normalize(&result.text) != EXPECTED {
        return Err(format!("unexpected Parakeet transcript: {:?}", result.text));
    }
    let timestamps = result
        .timestamps
        .as_deref()
        .ok_or("missing token timestamps")?;
    if !valid_timestamps(timestamps, result.tokens.len(), audio_seconds) {
        return Err("invalid Parakeet token timestamps".into());
    }
    Ok(())
}

fn normalize(text: &str) -> String {
    text.split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_ascii_lowercase)
        .collect::<Vec<_>>()
        .join(" ")
}

fn valid_timestamps(timestamps: &[f32], tokens: usize, duration: f64) -> bool {
    !timestamps.is_empty()
        && timestamps.len() == tokens
        && timestamps
            .iter()
            .all(|&stamp| (0.0..=duration + 0.08).contains(&f64::from(stamp)))
        && timestamps.windows(2).all(|pair| pair[0] <= pair[1])
}

#[cfg(test)]
mod tests {
    use super::{normalize, valid_timestamps, PartialCadence, PartialSchedule, EXPECTED};
    use crate::replay::{samples_for_ms, FRAME_SAMPLES};

    #[test]
    fn normalizes_case_and_punctuation_without_ignoring_words() {
        let reference =
            "Ask not what your country can do for you, ask what you can do for your country.";
        assert_eq!(normalize(reference), EXPECTED);
        assert_ne!(normalize("Ask what your country can do for you"), EXPECTED);
    }

    #[test]
    fn requires_bounded_ordered_timestamps_for_each_token() {
        assert!(valid_timestamps(&[0.0, 0.4, 0.4], 3, 1.0));
        assert!(!valid_timestamps(&[0.4, 0.0], 2, 1.0));
        assert!(!valid_timestamps(&[0.0, 1.9], 2, 1.0));
        assert!(!valid_timestamps(&[0.0], 2, 1.0));
    }

    fn scheduled_decodes(first_words: usize, extra_speech: bool) -> Vec<usize> {
        let mut audio = vec![0.06; samples_for_ms(3000)];
        if !extra_speech {
            audio[samples_for_ms(500)..samples_for_ms(900)].fill(0.0);
        }
        let mut schedule = PartialSchedule::new(PartialCadence::OPENING);
        let mut attempts = Vec::new();
        for (index, frame) in audio.chunks(FRAME_SAMPLES).enumerate() {
            let elapsed_ms = (index + 1) * 20;
            let available_audio = &audio[..samples_for_ms(elapsed_ms)];
            let scan = schedule.next_scan(elapsed_ms, available_audio, frame);
            if scan.is_some() {
                let words = if attempts.is_empty() { first_words } else { 0 };
                schedule.decoded(elapsed_ms, words);
                attempts.push(elapsed_ms);
            }
        }
        attempts
    }

    #[test]
    fn unresolved_speech_gets_one_retry_then_steady_cadence() {
        assert_eq!(scheduled_decodes(1, true), [500, 860, 1560, 2260, 2960]);
    }

    #[test]
    fn silence_or_sufficient_evidence_skips_the_retry() {
        assert_eq!(scheduled_decodes(0, false), [500, 1200, 1900, 2600]);
        assert_eq!(scheduled_decodes(2, true), [500, 1200, 1900, 2600]);
    }
}
