use serde_json::Value;
use sherpa_onnx::{
    GeneratedAudio, GenerationConfig, OfflineTts, OfflineTtsConfig, OfflineTtsKokoroModelConfig,
    OfflineTtsModelConfig,
};
use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
    process::{Command, ExitCode},
    time::{Duration, Instant},
};

const SENTENCE: &str = "The quick brown fox jumps over the lazy dog.";
const HEART_SPEAKER_ID: i32 = 3;
const WARM_RUNS: usize = 10;
const CUDA_ARENA_LIMIT_BYTES: u64 = 1280 * 1024 * 1024;

struct SynthesisMeasurement {
    audio: GeneratedAudio,
    model_load: Duration,
    warm_median: Duration,
}

fn main() -> ExitCode {
    match run_probe() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Kokoro CUDA probe failed: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run_probe() -> Result<(), String> {
    require_nvidia_device()?;
    let model_dir = env::var_os("KOKORO_MODEL_DIR")
        .map(PathBuf::from)
        .ok_or("set KOKORO_MODEL_DIR to the Kokoro v1.0 bundle")?;
    let working_dir = tempfile::tempdir().map_err(|error| error.to_string())?;
    let provider_file = working_dir.path().join("cuda.conf");
    let mut config = kokoro_config(&model_dir)?;
    config.model.provider = Some(format!("cuda:{}", provider_file.display()));
    write_cuda_options(&provider_file, None)?;
    let measurement = measure_synthesis(&config)?;
    let cuda_operations = verify_cuda_synthesis(&config, &provider_file, working_dir.path())?;

    if !measurement.audio.save("kokoro.wav") {
        return Err("could not write kokoro.wav".into());
    }

    let audio_duration =
        measurement.audio.samples().len() as f64 / f64::from(measurement.audio.sample_rate());
    println!("model_load_ms={:.1}", milliseconds(measurement.model_load));
    println!(
        "warm_synthesis_median_ms={:.1}",
        milliseconds(measurement.warm_median)
    );
    println!("audio_seconds={audio_duration:.3}");
    println!(
        "warm_realtime_factor={:.3}",
        measurement.warm_median.as_secs_f64() / audio_duration
    );
    for (operator, count) in cuda_operations {
        println!("cuda_operation={operator} count={count}");
    }
    println!("audio=kokoro.wav trace=kokoro-cuda-trace.json");
    Ok(())
}

fn require_nvidia_device() -> Result<(), String> {
    let gpu_list = Command::new("nvidia-smi")
        .arg("-L")
        .output()
        .map_err(|error| format!("an NVIDIA GPU is required; nvidia-smi failed: {error}"))?;
    if !gpu_list.status.success() || !String::from_utf8_lossy(&gpu_list.stdout).contains("GPU 0:") {
        return Err("an NVIDIA GPU is required; no device is visible through nvidia-smi".into());
    }
    Ok(())
}

fn kokoro_config(model_dir: &Path) -> Result<OfflineTtsConfig, String> {
    let english_lexicon = require_model_file(model_dir, "lexicon-us-en.txt")?;
    let chinese_lexicon = require_model_file(model_dir, "lexicon-zh.txt")?;

    Ok(OfflineTtsConfig {
        model: OfflineTtsModelConfig {
            kokoro: OfflineTtsKokoroModelConfig {
                model: Some(require_model_file(model_dir, "model.onnx")?),
                voices: Some(require_model_file(model_dir, "voices.bin")?),
                tokens: Some(require_model_file(model_dir, "tokens.txt")?),
                lexicon: Some(format!("{english_lexicon},{chinese_lexicon}")),
                length_scale: 1.0,
                ..Default::default()
            },
            num_threads: 2,
            ..Default::default()
        },
        ..Default::default()
    })
}

fn require_model_file(model_dir: &Path, name: &str) -> Result<String, String> {
    let path = model_dir.join(name);
    if !path.is_file() {
        return Err(format!("missing model file: {}", path.display()));
    }
    path.into_os_string()
        .into_string()
        .map_err(|path| format!("model filename is not UTF-8: {path:?}"))
}

fn load_kokoro(config: &OfflineTtsConfig) -> Result<OfflineTts, String> {
    OfflineTts::create(config).ok_or_else(|| "could not load Kokoro with CUDA requested".into())
}

fn measure_synthesis(config: &OfflineTtsConfig) -> Result<SynthesisMeasurement, String> {
    let load_start = Instant::now();
    let tts = load_kokoro(config)?;
    let model_load = load_start.elapsed();
    let audio = synthesize(&tts)?;
    validate_audio(&audio)?;
    let mut warm_times = [Duration::ZERO; WARM_RUNS];
    for elapsed in &mut warm_times {
        let start = Instant::now();
        let warm_audio = synthesize(&tts)?;
        *elapsed = start.elapsed();
        validate_audio(&warm_audio)?;
    }
    warm_times.sort_unstable();
    let middle = WARM_RUNS / 2;
    let warm_median = (warm_times[middle - 1] + warm_times[middle]) / 2;
    Ok(SynthesisMeasurement {
        audio,
        model_load,
        warm_median,
    })
}

fn synthesize(tts: &OfflineTts) -> Result<GeneratedAudio, String> {
    let generation = GenerationConfig {
        sid: HEART_SPEAKER_ID,
        speed: 1.0,
        ..Default::default()
    };
    tts.generate_with_config(SENTENCE, &generation, None::<fn(&[f32], f32) -> bool>)
        .ok_or_else(|| "Kokoro returned no audio".into())
}

fn validate_audio(audio: &GeneratedAudio) -> Result<(), String> {
    let samples = audio.samples();
    if audio.sample_rate() <= 0
        || !samples.iter().all(|sample| sample.is_finite())
        || !samples.iter().any(|sample| sample.abs() > 0.0001)
    {
        return Err("Kokoro returned silent or invalid audio".into());
    }
    Ok(())
}

fn write_cuda_options(provider_file: &Path, profile_prefix: Option<&Path>) -> Result<(), String> {
    let mut options = format!(
        "gpu_mem_limit={CUDA_ARENA_LIMIT_BYTES}\narena_extend_strategy=kSameAsRequested\n"
    );
    if let Some(prefix) = profile_prefix {
        options.push_str(&format!("ProfilingFilePrefix={}\n", prefix.display()));
    }
    fs::write(provider_file, options).map_err(|error| error.to_string())
}

fn verify_cuda_synthesis(
    config: &OfflineTtsConfig,
    provider_file: &Path,
    profile_dir: &Path,
) -> Result<BTreeMap<String, usize>, String> {
    let profile_prefix = profile_dir.join("onnxruntime");
    write_cuda_options(provider_file, Some(&profile_prefix))?;

    {
        let tts = load_kokoro(config)?;
        validate_audio(&synthesize(&tts)?)?;
    }

    let profile_path = fs::read_dir(profile_dir)
        .map_err(|error| error.to_string())?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| {
            path.extension()
                .is_some_and(|extension| extension == "json")
        })
        .ok_or("ONNX Runtime did not produce an inference trace")?;
    let trace = fs::read(profile_path).map_err(|error| error.to_string())?;
    fs::write("kokoro-cuda-trace.json", &trace).map_err(|error| error.to_string())?;
    validate_cuda_trace(&trace)
}

fn validate_cuda_trace(trace: &[u8]) -> Result<BTreeMap<String, usize>, String> {
    let events: Vec<Value> = serde_json::from_slice(trace).map_err(|error| error.to_string())?;
    let mut cuda_operations = BTreeMap::new();
    for event in events {
        if event["cat"] != "Node" {
            continue;
        }
        let args = &event["args"];
        let Some(operator) = args["op_name"].as_str() else {
            continue;
        };
        if !["MatMul", "Conv", "Gemm", "Attention"]
            .iter()
            .any(|family| operator.contains(family))
        {
            continue;
        }
        let provider = args["provider"].as_str().unwrap_or("unknown provider");
        if provider != "CUDAExecutionProvider" {
            return Err(format!(
                "Kokoro compute operation {operator} ran on {provider}"
            ));
        }
        *cuda_operations.entry(operator.to_owned()).or_default() += 1;
    }
    if cuda_operations.is_empty() {
        return Err("the trace contains no Kokoro compute operations on CUDA".into());
    }
    Ok(cuda_operations)
}

fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

#[cfg(test)]
mod tests {
    use super::validate_cuda_trace;

    #[test]
    fn accepts_cuda_compute_and_cpu_shape_operations() {
        let trace = br#"[
            {"cat":"Node","args":{"op_name":"FusedConv","provider":"CUDAExecutionProvider"}},
            {"cat":"Node","args":{"op_name":"MatMul","provider":"CUDAExecutionProvider"}},
            {"cat":"Node","args":{"op_name":"Shape","provider":"CPUExecutionProvider"}}
        ]"#;
        let operations = validate_cuda_trace(trace).unwrap();
        assert_eq!(operations.get("FusedConv"), Some(&1));
        assert_eq!(operations.get("MatMul"), Some(&1));
        assert_eq!(operations.len(), 2);
    }

    #[test]
    fn rejects_compute_on_cpu_even_when_cuda_did_work() {
        let trace = br#"[
            {"cat":"Node","args":{"op_name":"Conv","provider":"CUDAExecutionProvider"}},
            {"cat":"Node","args":{"op_name":"MatMul","provider":"CPUExecutionProvider"}}
        ]"#;
        let error = validate_cuda_trace(trace).unwrap_err();
        assert!(error.contains("MatMul") && error.contains("CPUExecutionProvider"));
    }

    #[test]
    fn rejects_a_trace_without_model_compute() {
        let trace = br#"[{"cat":"Session","name":"CUDAExecutionProvider"}]"#;
        assert!(validate_cuda_trace(trace)
            .unwrap_err()
            .contains("no Kokoro compute"));
    }
}
