mod final_compare;
mod nemotron;
mod parakeet;
mod pocket;
mod probe;
mod replay;

use final_compare::FinalCorpus;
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
        [model, directory, fixtures] if model == "nemotron-replay" => {
            probe::require_gpu()?;
            nemotron::run(Path::new(directory), Path::new(fixtures))
        }
        [model, directory, fixtures] if model == "parakeet-replay" => {
            probe::require_gpu()?;
            parakeet::run_replay(Path::new(directory), Path::new(fixtures))
        }
        [model, directory, fixtures] if model == "parakeet-final" => {
            probe::require_gpu()?;
            parakeet::run_final(
                Path::new(directory),
                Path::new(fixtures),
                FinalCorpus::Labeled,
            )
        }
        [model, directory, fixtures] if model == "parakeet-final-file" => {
            probe::require_gpu()?;
            parakeet::run_final(
                Path::new(directory),
                Path::new(fixtures),
                FinalCorpus::PrivateFile,
            )
        }
        [model, fixtures, nemo, onnx] if model == "parakeet-score-final" => {
            FinalCorpus::Labeled.report(Path::new(fixtures), Path::new(nemo), Path::new(onnx))
        }
        [model, fixtures, nemo, onnx] if model == "parakeet-score-file" => {
            FinalCorpus::PrivateFile.report(Path::new(fixtures), Path::new(nemo), Path::new(onnx))
        }
        _ => Err(
            "usage: speech-cuda-probes <pocket|parakeet|nemotron-replay|parakeet-replay|parakeet-final|parakeet-final-file> <model-directory> [fixture-directory], or <parakeet-score-final|parakeet-score-file> <fixture-directory> <nemo-log> <onnx-log>"
                .into(),
        ),
    }
}
