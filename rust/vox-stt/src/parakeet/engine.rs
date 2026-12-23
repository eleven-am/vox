//! The Parakeet model inside the CUDA worker: loading it with a verified
//! warm-up, and recognizing one window into text and token timestamps.

use std::{io, path::Path};

use sherpa_onnx::{OfflineRecognizer, OfflineRecognizerConfig, OfflineTransducerModelConfig, Wave};
use vox_runtime::cuda::{
    checked_asset,
    model_assets::{manifest_asset, PARAKEET_MANIFEST},
    provider, require_gpu, verify_placement,
};

use super::{valid_result, Recognition};
use crate::{Error, Result, MAX_WINDOW_SAMPLES, SAMPLE_RATE};

const CUDA_ARENA_BYTES: u64 = 2304 * 1024 * 1024;
const WAV_SHA256: &str = "148b936b43ce7c546a866e64da059f0458aee2d65e617f16e9d94f06e8d99ed6";
const WARMUP_TEXT: &str =
    "ask not what your country can do for you ask what you can do for your country";
pub(super) fn model_error(error: io::Error) -> Error {
    Error::Model(error.to_string())
}

fn model_asset(directory: &Path, filename: &str) -> Result<String> {
    manifest_asset(PARAKEET_MANIFEST, filename)
        .verify(directory)
        .map_err(model_error)
}

/// Loads Parakeet on `device`, proves its placement on the GPU, and checks it
/// transcribes the warm-up speech and a maximum-size window.

pub(super) fn load(
    directory: &Path,
    warmup: &Path,
    device: u32,
    startup: &Path,
) -> Result<OfflineRecognizer> {
    require_gpu().map_err(model_error)?;
    let transducer = OfflineTransducerModelConfig {
        encoder: Some(model_asset(directory, "encoder.onnx")?),
        decoder: Some(model_asset(directory, "decoder.onnx")?),
        joiner: Some(model_asset(directory, "joiner.onnx")?),
    };
    let tokens = model_asset(directory, "tokens.txt")?;
    let warmup = warmup_audio(warmup)?;
    let mut config = OfflineRecognizerConfig::default();
    config.model_config.transducer = transducer;
    config.model_config.tokens = Some(tokens);
    config.model_config.model_type = Some("nemo_transducer".into());
    config.model_config.num_threads = 2;

    {
        config.model_config.provider =
            Some(provider(startup, device, CUDA_ARENA_BYTES, true).map_err(model_error)?);
        let recognizer = create_recognizer(&config)?;
        verify_warmup(&recognizer, &warmup)?;
    }
    verify_placement(startup, 3).map_err(model_error)?;

    config.model_config.provider =
        Some(provider(startup, device, CUDA_ARENA_BYTES, false).map_err(model_error)?);
    let recognizer = create_recognizer(&config)?;
    verify_warmup(&recognizer, &warmup)?;
    let serving_window = serving_warmup_window(&warmup)?;
    if recognize(&recognizer, &serving_window)?.text.is_empty() {
        return Err(Error::Model(
            "Parakeet's maximum-window startup decode returned no speech".into(),
        ));
    }
    Ok(recognizer)
}

pub(super) fn serving_warmup_window(speech: &[f32]) -> Result<Vec<f32>> {
    if speech.is_empty() || speech.len() > MAX_WINDOW_SAMPLES {
        return Err(Error::Configuration(
            "expected Parakeet warm-up speech to fit in a serving window",
        ));
    }
    let mut window = Vec::with_capacity(MAX_WINDOW_SAMPLES);
    window.extend_from_slice(speech);
    window.resize(MAX_WINDOW_SAMPLES, 0.0);
    Ok(window)
}

fn create_recognizer(config: &OfflineRecognizerConfig) -> Result<OfflineRecognizer> {
    OfflineRecognizer::create(config).ok_or_else(|| Error::Model("could not load Parakeet".into()))
}

fn warmup_audio(path: &Path) -> Result<Vec<f32>> {
    let path = checked_asset(path, WAV_SHA256).map_err(model_error)?;
    let wave = Wave::read(&path).ok_or(Error::InvalidAudio("could not read CUDA warm-up WAV"))?;
    let rate = wave.sample_rate();
    if rate == SAMPLE_RATE as i32 {
        return Ok(wave.samples().to_vec());
    }
    let resampler = sherpa_onnx::LinearResampler::create(rate, SAMPLE_RATE as i32)
        .ok_or_else(|| Error::Model("could not initialize warm-up resampling".into()))?;
    Ok(resampler.resample(wave.samples(), true))
}

fn verify_warmup(recognizer: &OfflineRecognizer, audio: &[f32]) -> Result<()> {
    let result = recognize(recognizer, audio)?;
    let words = result
        .text
        .to_lowercase()
        .split_whitespace()
        .map(|word| word.trim_matches(|character: char| character.is_ascii_punctuation()))
        .collect::<Vec<_>>()
        .join(" ");
    if words != WARMUP_TEXT {
        return Err(Error::Model(
            "Parakeet warm-up failed its known transcript check".into(),
        ));
    }
    Ok(())
}

/// Recognizes one 16 kHz window; non-finite audio and inconsistent timestamps reject it.
pub(super) fn recognize(recognizer: &OfflineRecognizer, audio: &[f32]) -> Result<Recognition> {
    if audio.iter().any(|sample| !sample.is_finite()) {
        return Err(Error::InvalidAudio("non-finite sample sent to Parakeet"));
    }
    let stream = recognizer.create_stream();
    stream.set_option("remove_cjk_space", "0");
    stream.accept_waveform(SAMPLE_RATE as i32, audio);
    recognizer.decode(&stream);
    let result = stream
        .get_result()
        .ok_or_else(|| Error::Model("Parakeet returned no result".into()))?;
    let offsets = result
        .timestamps
        .unwrap_or_default()
        .into_iter()
        .map(|seconds| token_offset(seconds, audio.len()))
        .collect::<Result<Vec<_>>>()?;
    let durations = result
        .durations
        .unwrap_or_default()
        .into_iter()
        .map(|seconds| token_offset(seconds, audio.len()))
        .collect::<Result<Vec<_>>>()
        .unwrap_or_default();
    let mut result = Recognition {
        text: result.text.trim().into(),
        tokens: result.tokens,
        offsets,
        durations,
    };
    if !valid_result(&result, audio.len()) {
        return Err(Error::Rejected(
            "Parakeet returned inconsistent token timestamps".into(),
        ));
    }
    result.validate_token_durations(audio.len());
    Ok(result)
}

fn token_offset(seconds: f32, samples: usize) -> Result<u32> {
    let offset = (seconds * SAMPLE_RATE as f32).round();
    if !offset.is_finite() || offset < 0.0 || offset > (samples + SAMPLE_RATE as usize / 10) as f32
    {
        return Err(Error::Rejected(
            "Parakeet returned an out-of-range timestamp".into(),
        ));
    }
    Ok((offset as usize).min(samples) as u32)
}
