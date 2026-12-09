use crate::{
    pocket,
    probe::{self, CudaRun},
};
use serde_json::json;
use sherpa_onnx::{
    GenerationConfig, OfflineTts, OfflineTtsConfig, OfflineTtsKokoroModelConfig,
    OfflineTtsModelConfig,
};
use std::{
    io::Write,
    path::Path,
    process::{Command, Stdio},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const WARM_RUNS: usize = 5;
const SAMPLE_RATE: i32 = 24_000;
const AUDIBLE_LEVEL: f32 = 0.0001;
const CASES: [Case; 3] = [
    Case {
        id: "opening",
        text: "Hello. Can you hear me?",
        minimum_seconds: 0.65,
        maximum_seconds: 5.0,
    },
    Case {
        id: "names_and_numbers",
        text: "Roy, did you say Parakeet version three costs twelve dollars and fifty cents?",
        minimum_seconds: 2.0,
        maximum_seconds: 14.0,
    },
    Case {
        id: "sustained",
        text: "The assistant is preparing an unrelated report about railway timetables and coastal weather. Before I send the report to everyone who worked on the project, I will check the numbers once more. Can you read the final version this afternoon?",
        minimum_seconds: 7.0,
        maximum_seconds: 30.0,
    },
];

#[derive(Clone, Copy)]
struct Case {
    id: &'static str,
    text: &'static str,
    minimum_seconds: f64,
    maximum_seconds: f64,
}

#[derive(Clone, Copy)]
enum Arm {
    Pocket(i32),
    Kokoro,
}

impl Arm {
    fn parse(name: &str) -> Result<Self, String> {
        match name {
            "pocket-1" => Ok(Self::Pocket(1)),
            "pocket-2" => Ok(Self::Pocket(2)),
            "kokoro" => Ok(Self::Kokoro),
            _ => Err("expected pocket-1, pocket-2, or kokoro".into()),
        }
    }

    fn config(self, directory: &Path) -> Result<OfflineTtsConfig, String> {
        match self {
            Self::Pocket(_) => pocket::pocket_config(directory),
            Self::Kokoro => kokoro_config(directory),
        }
    }

    fn generation(self, directory: &Path) -> Result<GenerationConfig, String> {
        match self {
            Self::Pocket(steps) => pocket::generation(directory, steps),
            Self::Kokoro => Ok(GenerationConfig {
                sid: 3,
                speed: 1.0,
                ..Default::default()
            }),
        }
    }

    fn arena_mib(self) -> u64 {
        match self {
            Self::Pocket(_) => 768,
            Self::Kokoro => 1024,
        }
    }

    fn stages(self) -> &'static [&'static str] {
        match self {
            Self::Pocket(_) => pocket::STAGES,
            Self::Kokoro => &["kokoro"],
        }
    }
}

pub fn run(directory: &Path, name: &str) -> Result<(), String> {
    let arm = Arm::parse(name)?;
    let cuda = CudaRun::new(arm.arena_mib())?;
    let mut config = arm.config(directory)?;
    let generation = arm.generation(directory)?;
    config.model.provider = Some(cuda.provider(false)?);
    let start = Instant::now();
    let engine = load(&config)?;
    let ready = start.elapsed();
    println!(
        "{}",
        json!({"arm": name, "phase": "load", "model_load_ms": millis(ready)})
    );

    for (index, case) in CASES.into_iter().enumerate() {
        for iteration in 0..=WARM_RUNS {
            let result = measure(&engine, arm, &generation, case, false)?;
            report(name, case, iteration, index == 0 && iteration == 0, &result);
            if iteration == 0 && !result.audio.save(&format!("{name}-{}.wav", case.id)) {
                return Err(format!("could not save {} audio", case.id));
            }
        }
    }

    let cancelled = measure(&engine, arm, &generation, CASES[2], true)?;
    let full = measure(&engine, arm, &generation, CASES[2], false)?;
    if cancelled.audio.samples().len() >= full.audio.samples().len() {
        return Err("sustained reply did not stop early after the callback cancelled".into());
    }
    let after = measure(&engine, arm, &generation, CASES[0], false)?;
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
        measure(&traced, arm, &generation, CASES[0], false)?;
    }
    cuda.verify(arm.stages())?;
    println!(
        "{}",
        json!({"arm": name, "phase": "completed", "warm_runs_per_case": WARM_RUNS})
    );
    Ok(())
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
        })
    );
}

struct Measurement {
    audio: sherpa_onnx::GeneratedAudio,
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
}

impl Callbacks {
    fn accept(&mut self, pcm: &[f32], at: Duration, cancel: bool) -> bool {
        self.callbacks += 1;
        self.first_callback.get_or_insert(at);
        self.after_cancel |= self.cancelled;
        self.nonfinite |= pcm.iter().any(|sample| !sample.is_finite());
        self.delivered_samples += pcm.len();
        if pcm.iter().any(|sample| sample.abs() > AUDIBLE_LEVEL) {
            self.first_audio.get_or_insert(at);
            self.cancelled |= cancel;
        }
        !self.cancelled
    }
}

fn measure(
    engine: &OfflineTts,
    arm: Arm,
    generation: &GenerationConfig,
    case: Case,
    cancel: bool,
) -> Result<Measurement, String> {
    let start = Instant::now();
    let mut generation = generation.clone();
    generation.silence_scale = 1.0;
    let text = match arm {
        Arm::Pocket(_) => case.text,
        Arm::Kokoro => {
            generation.phoneme_codepoints = Some(phonemes(case.text)?);
            ""
        }
    };
    let callbacks = Arc::new(Mutex::new(Callbacks::default()));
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
    let callbacks = callbacks.lock().unwrap();
    verify_output(&audio, &callbacks, case, cancel)?;
    Ok(Measurement {
        audio,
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
) -> Result<(), String> {
    pocket::validate_audio(audio)?;
    if audio.sample_rate() != SAMPLE_RATE || callbacks.first_audio.is_none() || callbacks.nonfinite
    {
        return Err(format!(
            "{} emitted invalid, silent, or wrong-rate callback audio",
            case.id
        ));
    }
    if callbacks.delivered_samples != audio.samples().len() {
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
    fn all_arms_run_the_same_fixed_reply_cases() {
        assert_eq!(
            CASES.map(|case| case.id),
            ["opening", "names_and_numbers", "sustained"]
        );
        assert!(CASES.iter().all(|case| case.text.ends_with(['.', '?'])));
        assert!(Arm::parse("unknown").is_err());
    }
}
