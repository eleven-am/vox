//! The Parakeet CUDA worker process: its startup and request loop.

use std::{
    env,
    io::{self, Read, Write},
    path::Path,
};

use vox_runtime::cuda::{write_reply, Reply, STARTUP_MARKER};

use super::{
    engine::{load, model_error, recognize},
    Recognition,
};
use crate::{Error, Result, MAX_WINDOW_SAMPLES};

/// Runs the worker binary: loads Parakeet, reports ready, and serves windows
/// from stdin until it closes, reporting a fatal error as [`Reply::Failed`].
pub fn run_cuda_worker() -> Result<()> {
    let mut output = io::stdout().lock();
    let result = run(&mut io::stdin().lock(), &mut output);
    if let Err(error) = &result {
        let _ = write_reply(
            &mut output,
            &Reply::<Recognition>::Failed {
                reason: error.to_string(),
            },
        );
    }
    result
}

fn run(input: &mut impl Read, output: &mut impl Write) -> Result<()> {
    let arguments: Vec<_> = env::args_os().skip(1).collect();
    let [directory, warmup, device, startup] = arguments.as_slice() else {
        return Err(Error::Configuration("expected Parakeet directory, warm-up WAV, CUDA device, and a private startup directory"));
    };
    let device = device
        .to_str()
        .and_then(|value| value.parse::<u32>().ok())
        .ok_or(Error::Configuration(
            "expected a nonnegative CUDA device ordinal",
        ))?;
    let recognizer = load(
        Path::new(directory),
        Path::new(warmup),
        device,
        Path::new(startup),
    )?;
    eprintln!("{STARTUP_MARKER}");
    write_reply(output, &Reply::<Recognition>::Ready).map_err(model_error)?;
    serve(input, output, |audio| recognize(&recognizer, audio))
}

/// Answers Parakeet windows read from `input` until it closes.
///
/// Each request is a little-endian `u32` sample count followed by that many
/// `f32` samples. A window that is invalid or yields an unusable transcript is
/// answered with [`Reply::Rejected`] and the worker keeps serving. An engine
/// failure, an invalid window size, a short read or a failed write ends the
/// loop with an error, which the caller reports as [`Reply::Failed`] before the
/// worker exits.
fn serve(
    input: &mut impl Read,
    output: &mut impl Write,
    mut transcribe: impl FnMut(&[f32]) -> Result<Recognition>,
) -> Result<()> {
    let mut pcm = Vec::new();
    let mut audio = Vec::new();
    while let Some(samples) = window_size(input)? {
        pcm.resize(samples * 4, 0);
        input.read_exact(&mut pcm).map_err(Error::Resource)?;
        audio.clear();
        audio.extend(
            pcm.as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| f32::from_le_bytes(*bytes)),
        );
        let reply = match transcribe(&audio) {
            Ok(output) => Reply::Output { output },
            Err(error) => Reply::Rejected {
                reason: rejection_reason(error)?,
            },
        };
        write_reply(output, &reply).map_err(model_error)?;
    }
    Ok(())
}

/// Returns the reason to reject one window with, or `error` itself when it is
/// an engine failure that must end the worker.
fn rejection_reason(error: Error) -> Result<String> {
    match error {
        Error::Rejected(reason) => Ok(reason),
        Error::InvalidAudio(reason) => Ok(reason.into()),
        error => Err(error),
    }
}

fn window_size(input: &mut impl Read) -> Result<Option<usize>> {
    let mut length = [0; 4];
    if input.read(&mut length[..1]).map_err(Error::Resource)? == 0 {
        return Ok(None);
    }
    input
        .read_exact(&mut length[1..])
        .map_err(Error::Resource)?;
    let samples = u32::from_le_bytes(length) as usize;
    if !(1..=MAX_WINDOW_SAMPLES).contains(&samples) {
        return Err(Error::InvalidAudio("invalid CUDA worker input size"));
    }
    Ok(Some(samples))
}

#[cfg(test)]
#[path = "worker_tests.rs"]
mod tests;
