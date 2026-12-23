//! CUDA execution-provider configuration and the proof that a model's compute
//! ran on it.

use std::{
    fs::{self, File},
    io,
    path::{Path, PathBuf},
};

use serde_json::Value;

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

/// Writes the CUDA provider options for `device` into `directory` and returns
/// the provider string that names them.
///
/// The arena is capped at `arena_bytes`. With `profile`, the provider also
/// writes per-stage placement traces into `directory` for
/// [`verify_placement`].
pub fn provider(
    directory: &Path,
    device: u32,
    arena_bytes: u64,
    profile: bool,
) -> io::Result<String> {
    let mut options = format!(
        "device_id={device}\ngpu_mem_limit={arena_bytes}\narena_extend_strategy=kSameAsRequested\n"
    );
    if profile {
        options.push_str(&format!(
            "ProfilingFilePrefix={}\n",
            directory.join("placement").display()
        ));
    }
    let path = directory.join("cuda.conf");
    fs::write(&path, options)?;
    Ok(format!("cuda:{}", path.display()))
}

/// Checks that `directory` holds one placement trace per model stage and that
/// every compute operator in each ran on the CUDA execution provider.
pub fn verify_placement(directory: &Path, stages: usize) -> io::Result<()> {
    let mut traces = 0;
    for entry in fs::read_dir(directory)? {
        let path: PathBuf = entry?.path();
        if path.extension().is_none_or(|ext| ext != "json") {
            continue;
        }
        verify_trace(serde_json::from_reader(File::open(&path)?).map_err(io::Error::other)?)?;
        traces += 1;
    }
    if traces != stages {
        return Err(io::Error::other(format!(
            "expected {stages} CUDA stage traces, found {traces}"
        )));
    }
    Ok(())
}

fn verify_trace(events: Vec<Value>) -> io::Result<()> {
    let mut cuda_compute = false;
    for event in events.iter().filter(|event| event["cat"] == "Node") {
        let Some(operator) = event["args"]["op_name"].as_str() else {
            continue;
        };
        if !COMPUTE_FAMILIES
            .iter()
            .any(|family| operator.contains(family))
        {
            continue;
        }
        if event["args"]["provider"] != "CUDAExecutionProvider" {
            return Err(io::Error::other(format!(
                "operator {operator} fell back from CUDA"
            )));
        }
        cuda_compute = true;
    }
    if !cuda_compute {
        return Err(io::Error::other("model stage did not run compute on CUDA"));
    }
    Ok(())
}
