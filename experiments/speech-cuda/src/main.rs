mod parakeet;
mod pocket;
mod probe;

use std::{env, path::Path, process::ExitCode};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Speech CUDA probe failed: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [model, directory] if model == "pocket" => {
            probe::require_gpu()?;
            pocket::run(Path::new(directory))
        }
        [model, directory] if model == "parakeet" => {
            probe::require_gpu()?;
            parakeet::run(Path::new(directory))
        }
        _ => Err("usage: speech-cuda-probes <pocket|parakeet> <model-directory>".into()),
    }
}
