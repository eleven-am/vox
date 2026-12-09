use crate::{
    pocket,
    probe::{self, CudaRun},
};
use serde_json::json;
use sherpa_onnx::{
    GenerationConfig, OfflineTts, OfflineTtsConfig, OfflineTtsKokoroModelConfig,
    OfflineTtsModelConfig, Wave,
};
use std::{
    fs,
    io::Write,
    path::Path,
    process::{Command, Stdio},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const WARM_RUNS: usize = 5;
const SAMPLE_RATE: i32 = 24_000;
const AUDIBLE_LEVEL: f32 = 0.0001;
const OPENING: Case = Case {
    id: "opening",
    text: "Hello. Can you hear me?",
    minimum_seconds: 0.65,
    maximum_seconds: 5.0,
};
const SUSTAINED: Case = Case {
    id: "sustained",
    text: "The assistant is preparing an unrelated report about railway timetables and coastal weather. Before I send the report to everyone who worked on the project, I will check the numbers once more. Can you read the final version this afternoon?",
    minimum_seconds: 7.0,
    maximum_seconds: 30.0,
};
const REPLY_CASES: [Case; 3] = [
    OPENING,
    Case {
        id: "names_and_numbers",
        text: "Roy, did you say Parakeet version three costs twelve dollars and fifty cents?",
        minimum_seconds: 2.0,
        maximum_seconds: 14.0,
    },
    SUSTAINED,
];
const QUALITY_CASES: [Case; 3] = [
    Case {
        id: "short_reply",
        text: "Sure, let's go.",
        minimum_seconds: 0.45,
        maximum_seconds: 4.0,
    },
    Case {
        id: "cafe",
        text: "The rain has finally stopped, so let's walk to the corner café and grab a coffee.",
        minimum_seconds: 2.0,
        maximum_seconds: 12.0,
    },
    Case {
        id: "two_sentences",
        text: "The rain has finally stopped. Want to grab a coffee?",
        minimum_seconds: 1.5,
        maximum_seconds: 8.0,
    },
];

#[derive(Clone, Copy)]
struct Case {
    id: &'static str,
    text: &'static str,
    minimum_seconds: f64,
    maximum_seconds: f64,
}

struct Arm {
    engine: Engine,
    cases: [Case; 3],
}

#[derive(Clone, Copy)]
enum Engine {
    Pocket(i32),
    Fantine(Fantine),
    Kokoro,
}

#[derive(Clone, Copy)]
enum Fantine {
    Original,
    EndsInPause,
    LowerTemperature,
}

impl Fantine {
    fn reference_name(self) -> &'static str {
        match self {
            Self::Original => "fantine.wav",
            Self::EndsInPause | Self::LowerTemperature => "fantine-pause.wav",
        }
    }

    fn generation(self, directory: &Path) -> Result<GenerationConfig, String> {
        let name = self.reference_name();
        let path = probe::model_file(directory, name)?;
        let reference = Wave::read(&path).ok_or_else(|| format!("could not read {name}"))?;
        if reference.sample_rate() != SAMPLE_RATE
            || reference.samples().len() != 3 * SAMPLE_RATE as usize
        {
            return Err(format!(
                "{name} must contain exactly three seconds at 24 kHz"
            ));
        }
        let mut generation = pocket::generation_with_reference(&reference, 2);
        if matches!(self, Self::LowerTemperature) {
            generation
                .extra
                .get_or_insert_with(Default::default)
                .insert("temperature".into(), json!(0.3));
        }
        Ok(generation)
    }
}

impl Arm {
    fn parse(name: &str) -> Result<Self, String> {
        let (engine, cases) = match name {
            "pocket-1" => (Engine::Pocket(1), REPLY_CASES),
            "pocket-2" => (Engine::Pocket(2), REPLY_CASES),
            "kokoro" => (Engine::Kokoro, REPLY_CASES),
            "fantine-original" => (Engine::Fantine(Fantine::Original), QUALITY_CASES),
            "fantine-pause" => (Engine::Fantine(Fantine::EndsInPause), QUALITY_CASES),
            "fantine-pause-low-temp" => (Engine::Fantine(Fantine::LowerTemperature), QUALITY_CASES),
            "kokoro-quality" => (Engine::Kokoro, QUALITY_CASES),
            _ => return Err(format!("unknown TTS benchmark arm {name:?}")),
        };
        Ok(Self { engine, cases })
    }
}

impl Engine {
    fn uses_worker_silence_scale(self) -> bool {
        matches!(self, Self::Fantine(_))
    }

    fn config(self, directory: &Path) -> Result<OfflineTtsConfig, String> {
        match self {
            Self::Pocket(_) | Self::Fantine(_) => pocket::pocket_config(directory),
            Self::Kokoro => kokoro_config(directory),
        }
    }

    fn generation(self, directory: &Path) -> Result<GenerationConfig, String> {
        match self {
            Self::Pocket(steps) => pocket::generation(directory, steps),
            Self::Fantine(settings) => settings.generation(directory),
            Self::Kokoro => Ok(GenerationConfig {
                sid: 3,
                speed: 1.0,
                ..Default::default()
            }),
        }
    }

    fn arena_mib(self) -> u64 {
        match self {
            Self::Pocket(_) | Self::Fantine(_) => 768,
            Self::Kokoro => 1024,
        }
    }

    fn stages(self) -> &'static [&'static str] {
        match self {
            Self::Pocket(_) | Self::Fantine(_) => pocket::STAGES,
            Self::Kokoro => &["kokoro"],
        }
    }
}

pub fn run(directory: &Path, name: &str) -> Result<(), String> {
    let Arm {
        engine: model,
        cases,
    } = Arm::parse(name)?;
    let cuda = CudaRun::new(model.arena_mib())?;
    let mut config = model.config(directory)?;
    let generation = model.generation(directory)?;
    config.model.provider = Some(cuda.provider(false)?);
    let start = Instant::now();
    let engine = load(&config)?;
    let ready = start.elapsed();
    println!(
        "{}",
        json!({"arm": name, "phase": "load", "model_load_ms": millis(ready)})
    );

    for (index, case) in cases.into_iter().enumerate() {
        for iteration in 0..=WARM_RUNS {
            let capture = iteration == 0 && model.uses_worker_silence_scale();
            let result = measure(
                &engine,
                model,
                &generation,
                case,
                RunMode::Render { capture },
            )?;
            report(name, case, iteration, index == 0 && iteration == 0, &result);
            if iteration == 0 {
                save_audio(name, case, &result)?;
            }
        }
    }

    let cancelled = measure(&engine, model, &generation, SUSTAINED, RunMode::Cancel)?;
    let full = measure(&engine, model, &generation, SUSTAINED, RunMode::WARM)?;
    if cancelled.decoder_samples >= full.decoder_samples {
        return Err("sustained reply did not stop early after the callback cancelled".into());
    }
    let after = measure(&engine, model, &generation, OPENING, RunMode::WARM)?;
    println!(
        "{}",
        json!({
            "arm": name, "phase": "cancellation", "cancelled_callbacks": cancelled.callbacks,
            "samples": cancelled.audio.samples().len(),
            "cancel_to_return_ms": millis(cancelled.complete.saturating_sub(cancelled.first_audio)),
            "next_request_first_audio_ms": millis(after.first_audio),
        })
    );
    drop(engine);

    config.model.provider = Some(cuda.provider(true)?);
    {
        let traced = load(&config)?;
        measure(&traced, model, &generation, OPENING, RunMode::WARM)?;
    }
    cuda.verify(model.stages())?;
    println!(
        "{}",
        json!({"arm": name, "phase": "completed", "warm_runs_per_case": WARM_RUNS})
    );
    Ok(())
}

fn save_audio(name: &str, case: Case, result: &Measurement) -> Result<(), String> {
    let stem = format!("{name}-{}", case.id);
    write_float_pcm(&format!("{stem}.f32le"), result.audio.samples())?;
    if let Some(decoder_pcm) = &result.decoder_pcm {
        write_float_pcm(&format!("{stem}.decoder.f32le"), decoder_pcm)?;
    }
    let path = format!("{stem}.wav");
    if !result.audio.save(&path) {
        return Err(format!("could not save {path}"));
    }
    Ok(())
}

fn write_float_pcm(path: &str, samples: &[f32]) -> Result<(), String> {
    let bytes = encode_float_pcm(samples);
    fs::write(path, bytes).map_err(|error| format!("could not save {path}: {error}"))
}

fn encode_float_pcm(samples: &[f32]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect()
}

fn report(name: &str, case: Case, iteration: usize, cold: bool, result: &Measurement) {
    let seconds = result.audio.samples().len() as f64 / f64::from(SAMPLE_RATE);
    println!(
        "{}",
        json!({
            "arm": name, "phase": "reply", "case": case.id, "iteration": iteration,
            "cold_inference": cold, "first_callback_ms": millis(result.first_callback),
            "first_audio_ms": millis(result.first_audio), "complete_ms": millis(result.complete),
            "audio_seconds": seconds, "rtf": result.complete.as_secs_f64() / seconds,
            "callbacks": result.callbacks, "sample_rate": result.audio.sample_rate(),
            "decoder_samples": result.decoder_samples,
            "returned_samples": result.audio.samples().len(),
        })
    );
}

struct Measurement {
    audio: sherpa_onnx::GeneratedAudio,
    decoder_pcm: Option<Vec<f32>>,
    decoder_samples: usize,
    callbacks: usize,
    first_callback: Duration,
    first_audio: Duration,
    complete: Duration,
}

#[derive(Default)]
struct Callbacks {
    callbacks: usize,
    delivered_samples: usize,
    first_callback: Option<Duration>,
    first_audio: Option<Duration>,
    cancelled: bool,
    after_cancel: bool,
    nonfinite: bool,
    captured_pcm: Option<Vec<f32>>,
}

impl Callbacks {
    fn accept(&mut self, pcm: &[f32], at: Duration, cancel: bool) -> bool {
        self.callbacks += 1;
        self.first_callback.get_or_insert(at);
        self.after_cancel |= self.cancelled;
        self.nonfinite |= pcm.iter().any(|sample| !sample.is_finite());
        self.delivered_samples += pcm.len();
        if let Some(captured_pcm) = &mut self.captured_pcm {
            captured_pcm.extend_from_slice(pcm);
        }
        if pcm.iter().any(|sample| sample.abs() > AUDIBLE_LEVEL) {
            self.first_audio.get_or_insert(at);
            self.cancelled |= cancel;
        }
        !self.cancelled
    }
}

#[derive(Clone, Copy)]
enum RunMode {
    Render { capture: bool },
    Cancel,
}

impl RunMode {
    const WARM: Self = Self::Render { capture: false };
}

fn measure(
    engine: &OfflineTts,
    model: Engine,
    generation: &GenerationConfig,
    case: Case,
    mode: RunMode,
) -> Result<Measurement, String> {
    let start = Instant::now();
    let mut generation = generation.clone();
    let cancel = matches!(mode, RunMode::Cancel);
    let preserves_decoder_length = cancel || !model.uses_worker_silence_scale();
    if preserves_decoder_length {
        generation.silence_scale = 1.0;
    }
    let text = match model {
        Engine::Pocket(_) | Engine::Fantine(_) => case.text,
        Engine::Kokoro => {
            generation.phoneme_codepoints = Some(phonemes(case.text)?);
            ""
        }
    };
    let capture = matches!(mode, RunMode::Render { capture: true });
    let callbacks = Arc::new(Mutex::new(Callbacks {
        captured_pcm: capture.then(Vec::new),
        ..Callbacks::default()
    }));
    let observed = Arc::clone(&callbacks);
    let audio = engine
        .generate_with_config(
            text,
            &generation,
            Some(move |pcm: &[f32], _: f32| {
                observed
                    .lock()
                    .unwrap()
                    .accept(pcm, start.elapsed(), cancel)
            }),
        )
        .ok_or_else(|| format!("{} returned no audio", case.id))?;
    let complete = start.elapsed();
    let mut callbacks = callbacks.lock().unwrap();
    verify_output(&audio, &callbacks, case, cancel, preserves_decoder_length)?;
    Ok(Measurement {
        audio,
        decoder_pcm: callbacks.captured_pcm.take(),
        decoder_samples: callbacks.delivered_samples,
        callbacks: callbacks.callbacks,
        first_callback: callbacks.first_callback.unwrap(),
        first_audio: callbacks.first_audio.unwrap(),
        complete,
    })
}

fn verify_output(
    audio: &sherpa_onnx::GeneratedAudio,
    callbacks: &Callbacks,
    case: Case,
    cancel: bool,
    preserves_decoder_length: bool,
) -> Result<(), String> {
    pocket::validate_audio(audio)?;
    if audio.sample_rate() != SAMPLE_RATE || callbacks.first_audio.is_none() || callbacks.nonfinite
    {
        return Err(format!(
            "{} emitted invalid, silent, or wrong-rate callback audio",
            case.id
        ));
    }
    if audio.samples().len() > callbacks.delivered_samples
        || (preserves_decoder_length && callbacks.delivered_samples != audio.samples().len())
    {
        return Err(format!(
            "{} callback and returned sample counts disagree",
            case.id
        ));
    }
    if callbacks.after_cancel || callbacks.cancelled != cancel {
        return Err(format!(
            "{} acknowledged cancellation but emitted stale PCM",
            case.id
        ));
    }
    let seconds = audio.samples().len() as f64 / f64::from(SAMPLE_RATE);
    if !cancel && !(case.minimum_seconds..=case.maximum_seconds).contains(&seconds) {
        return Err(format!(
            "{} produced an unexpected duration: {seconds:.2} seconds",
            case.id
        ));
    }
    Ok(())
}

fn load(config: &OfflineTtsConfig) -> Result<OfflineTts, String> {
    let engine = OfflineTts::create(config).ok_or("could not load synthesis model")?;
    if engine.sample_rate() != SAMPLE_RATE {
        return Err(format!(
            "expected {SAMPLE_RATE} Hz, got {}",
            engine.sample_rate()
        ));
    }
    Ok(engine)
}

fn kokoro_config(directory: &Path) -> Result<OfflineTtsConfig, String> {
    Ok(OfflineTtsConfig {
        model: OfflineTtsModelConfig {
            kokoro: OfflineTtsKokoroModelConfig {
                model: Some(probe::model_file(directory, "model.onnx")?),
                tokens: Some(probe::model_file(directory, "tokens.txt")?),
                voices: Some(probe::model_file(directory, "voices.bin")?),
                ..Default::default()
            },
            num_threads: 2,
            ..Default::default()
        },
        max_num_sentences: 1,
        ..Default::default()
    })
}

fn phonemes(text: &str) -> Result<Vec<Vec<i32>>, String> {
    let mut child = Command::new("espeak-ng")
        .args(["-q", "--ipa", "-v", "en-us", "--stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|error| error.to_string())?;
    child
        .stdin
        .take()
        .ok_or("missing eSpeak input")?
        .write_all(text.as_bytes())
        .map_err(|error| error.to_string())?;
    let result = child
        .wait_with_output()
        .map_err(|error| error.to_string())?;
    if !result.status.success() {
        return Err("eSpeak NG failed".into());
    }
    let ipa = std::str::from_utf8(&result.stdout).map_err(|error| error.to_string())?;
    let mut sentences = ipa
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(|line| line.chars().map(|symbol| symbol as i32).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    if let Some((line, terminal)) = sentences.last_mut().zip(text.chars().last()) {
        if matches!(terminal, '.' | '?' | '!') {
            line.push(terminal as i32);
        }
    }
    if sentences.is_empty() || sentences.iter().any(|sentence| sentence.len() > 220) {
        return Err("eSpeak returned no phonemes or exceeded the Kokoro piece bound".into());
    }
    Ok(sentences)
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silent_callback_is_not_first_audio_and_post_cancel_pcm_is_detected() {
        let mut callbacks = Callbacks::default();
        assert!(callbacks.accept(&[0.0; 20], Duration::from_millis(8), true));
        assert!(!callbacks.accept(&[0.01; 10], Duration::from_millis(28), true));
        assert_eq!(callbacks.first_callback, Some(Duration::from_millis(8)));
        assert_eq!(callbacks.first_audio, Some(Duration::from_millis(28)));
        assert!(!callbacks.after_cancel);
        assert!(!callbacks.accept(&[0.01; 10], Duration::from_millis(31), true));
        assert!(callbacks.after_cancel);
    }

    #[test]
    fn existing_arms_keep_the_fixed_reply_cases() {
        assert_eq!(
            Arm::parse("kokoro").unwrap().cases.map(|case| case.id),
            ["opening", "names_and_numbers", "sustained"]
        );
        assert!(Arm::parse("unknown").is_err());
    }

    #[test]
    fn quality_arms_render_identical_texts() {
        let cases = Arm::parse("kokoro-quality").unwrap().cases;
        for name in [
            "fantine-original",
            "fantine-pause",
            "fantine-pause-low-temp",
        ] {
            assert_eq!(
                Arm::parse(name).unwrap().cases.map(|case| case.text),
                cases.map(|case| case.text)
            );
        }
        assert_eq!(
            cases.map(|case| case.id),
            ["short_reply", "cafe", "two_sentences"]
        );
    }

    #[test]
    fn float_capture_preserves_sub_pcm16_and_unclamped_samples() {
        let samples = [1.25, -1.5, 0.000001, -0.0];
        let bytes = encode_float_pcm(&samples);
        let decoded: Vec<_> = bytes
            .chunks_exact(4)
            .map(|sample| f32::from_le_bytes(sample.try_into().unwrap()).to_bits())
            .collect();
        assert_eq!(decoded, samples.map(f32::to_bits));
    }

    #[test]
    fn decoder_capture_keeps_callback_samples_without_changing_cancellation() {
        let mut callbacks = Callbacks {
            captured_pcm: Some(Vec::new()),
            ..Callbacks::default()
        };
        assert!(callbacks.accept(&[0.0, 0.000001], Duration::ZERO, false));
        assert!(!callbacks.accept(&[0.75, -1.25], Duration::from_millis(10), true));
        assert_eq!(
            callbacks.captured_pcm.as_deref(),
            Some(&[0.0, 0.000001, 0.75, -1.25][..])
        );
        assert_eq!(callbacks.first_audio, Some(Duration::from_millis(10)));
        assert!(!callbacks.after_cancel);
    }
}
