use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};
use tempfile::TempDir;

const WARM_RUNS: usize = 10;
const COMPUTE_FAMILIES: &[&str] = &[
    "MatMul",
    "Conv",
    "Gemm",
    "Attention",
    "LSTM",
    "GRU",
    "RNN",
    "Fft",
];

pub fn require_gpu() -> Result<(), String> {
    let gpu = Command::new("nvidia-smi")
        .args(["--query-gpu=name", "--format=csv,noheader"])
        .output()
        .map_err(|error| format!("an NVIDIA GPU is required: {error}"))?;
    let name = String::from_utf8_lossy(&gpu.stdout);
    if !gpu.status.success() || name.trim().is_empty() {
        return Err("an NVIDIA GPU is required: no visible device".into());
    }
    println!("gpu={}", name.trim());
    Ok(())
}

pub fn model_file(directory: &Path, name: &str) -> Result<String, String> {
    let path = directory.join(name);
    if !path.is_file() {
        return Err(format!("missing {}", path.display()));
    }
    path.into_os_string()
        .into_string()
        .map_err(|path| format!("invalid model path: {path:?}"))
}

pub struct CudaRun {
    directory: TempDir,
    arena_mib: u64,
}

impl CudaRun {
    pub fn new(arena_mib: u64) -> Result<Self, String> {
        let directory = tempfile::tempdir().map_err(|error| error.to_string())?;
        Ok(Self {
            directory,
            arena_mib,
        })
    }

    pub fn provider(&self, trace: bool) -> Result<String, String> {
        let arena_bytes = self.arena_mib * 1024 * 1024;
        let mut options =
            format!("gpu_mem_limit={arena_bytes}\narena_extend_strategy=kSameAsRequested\n");
        if trace {
            options.push_str(&format!(
                "ProfilingFilePrefix={}\n",
                self.directory.path().join("onnxruntime").display()
            ));
        }
        let config = self.directory.path().join("cuda.conf");
        fs::write(&config, options).map_err(|error| error.to_string())?;
        Ok(format!("cuda:{}", config.display()))
    }

    pub fn verify(&self, stages: &[&str]) -> Result<(), String> {
        let traces = self.trace_files()?;
        if traces.len() != stages.len() {
            return Err(format!(
                "expected {} distinct ONNX Runtime traces, found {}; stage placement unverified",
                stages.len(),
                traces.len()
            ));
        }
        let mut all_cuda = true;
        for (stage, path) in stages.iter().zip(traces) {
            let trace = fs::read(&path).map_err(|error| error.to_string())?;
            let placement = trace_placement(&trace, stage)?;
            println!(
                "stage={stage} cuda_compute={} fallback_compute={} fallback_operators={:?}",
                placement.cuda_count, placement.fallback_count, placement.fallback_operators
            );
            all_cuda &= placement.cuda_count > 0 && placement.fallback_count == 0;
            fs::write(format!("{stage}-trace.json"), trace).map_err(|error| error.to_string())?;
        }
        if !all_cuda {
            return Err("one or more stages did not put all checked compute on CUDA".into());
        }
        println!("cuda_validation=pass");
        Ok(())
    }

    fn trace_files(&self) -> Result<Vec<PathBuf>, String> {
        let mut traces = Vec::new();
        for entry in fs::read_dir(self.directory.path()).map_err(|error| error.to_string())? {
            let path = entry.map_err(|error| error.to_string())?.path();
            if path.extension().and_then(|extension| extension.to_str()) == Some("json") {
                traces.push(path);
            }
        }
        traces.sort_unstable();
        Ok(traces)
    }
}

#[derive(Default)]
struct Placement {
    cuda_count: usize,
    fallback_count: usize,
    fallback_operators: BTreeMap<String, usize>,
}

fn trace_placement(trace: &[u8], stage: &str) -> Result<Placement, String> {
    let events: Vec<Value> = serde_json::from_slice(trace).map_err(|error| error.to_string())?;
    let mut placement = Placement::default();
    for event in events {
        if event["cat"] != "Node" {
            continue;
        }
        let args = &event["args"];
        let Some(operator) = args["op_name"].as_str() else {
            continue;
        };
        let is_text_embedding = stage == "text_conditioner" && operator == "Gather";
        if !is_text_embedding
            && !COMPUTE_FAMILIES
                .iter()
                .any(|family| operator.contains(family))
        {
            continue;
        }
        if args["provider"] == "CUDAExecutionProvider" {
            placement.cuda_count += 1;
        } else {
            placement.fallback_count += 1;
            let provider = args["provider"].as_str().unwrap_or("unknown provider");
            let key = format!("{operator} on {provider}");
            *placement.fallback_operators.entry(key).or_default() += 1;
        }
    }
    Ok(placement)
}

pub struct Measurement {
    pub model_load: Duration,
    pub first_inference: Duration,
    pub median_inference: Duration,
}

pub fn measure<Engine, Output>(
    load: impl FnOnce() -> Result<Engine, String>,
    run: impl Fn(&Engine) -> Result<Output, String>,
    validate: impl Fn(&Output) -> Result<(), String>,
) -> Result<(Output, Measurement), String> {
    let start = Instant::now();
    let engine = load()?;
    let model_load = start.elapsed();
    let start = Instant::now();
    let output = run(&engine)?;
    let first_inference = start.elapsed();
    validate(&output)?;
    let mut timings = [Duration::ZERO; WARM_RUNS];
    for elapsed in &mut timings {
        let start = Instant::now();
        let output = run(&engine)?;
        *elapsed = start.elapsed();
        validate(&output)?;
    }
    timings.sort_unstable();
    let middle = WARM_RUNS / 2;
    let measurement = Measurement {
        model_load,
        first_inference,
        median_inference: (timings[middle - 1] + timings[middle]) / 2,
    };
    Ok((output, measurement))
}

impl Measurement {
    pub fn report(&self, audio_seconds: f64) {
        println!(
            "model_load_ms={:.1}",
            self.model_load.as_secs_f64() * 1000.0
        );
        println!(
            "first_inference_ms={:.1}",
            self.first_inference.as_secs_f64() * 1000.0
        );
        println!("warm_runs={WARM_RUNS}");
        println!(
            "warm_median_ms={:.1}",
            self.median_inference.as_secs_f64() * 1000.0
        );
        println!("audio_seconds={audio_seconds:.3}");
        println!(
            "warm_realtime_factor={:.4}",
            self.median_inference.as_secs_f64() / audio_seconds
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{trace_placement, CudaRun};

    #[test]
    fn distinguishes_gpu_compute_from_cpu_fallback_and_shape_bookkeeping() {
        let trace = br#"[
            {"cat":"Node","args":{"op_name":"Conv","provider":"CUDAExecutionProvider"}},
            {"cat":"Node","args":{"op_name":"LSTM","provider":"CPUExecutionProvider"}},
            {"cat":"Node","args":{"op_name":"Shape","provider":"CPUExecutionProvider"}}
        ]"#;
        let placement = trace_placement(trace, "encoder").unwrap();
        assert_eq!(placement.cuda_count, 1);
        assert_eq!(placement.fallback_count, 1);
        assert_eq!(
            placement
                .fallback_operators
                .get("LSTM on CPUExecutionProvider"),
            Some(&1)
        );
    }

    #[test]
    fn text_embedding_gather_requires_cuda_without_counting_other_stage_bookkeeping() {
        let trace = br#"[
            {"cat":"Node","args":{"op_name":"Gather","provider":"CUDAExecutionProvider"}},
            {"cat":"Node","args":{"op_name":"Gather","provider":"CPUExecutionProvider"}}
        ]"#;
        let embedding = trace_placement(trace, "text_conditioner").unwrap();
        assert_eq!((embedding.cuda_count, embedding.fallback_count), (1, 1));
        let decoder = trace_placement(trace, "audio_decoder").unwrap();
        assert_eq!((decoder.cuda_count, decoder.fallback_count), (0, 0));
    }

    #[test]
    fn missing_stage_trace_cannot_pass() {
        let cuda = CudaRun::new(1).unwrap();
        let error = cuda.verify(&["encoder", "decoder", "joiner"]).unwrap_err();
        assert!(error.contains("stage placement unverified"));
    }
}
