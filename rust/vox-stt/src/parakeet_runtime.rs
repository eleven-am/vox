use std::{
    env,
    io::{self, Read, Write},
    path::Path,
};

use sherpa_onnx::{OfflineRecognizer, OfflineRecognizerConfig, OfflineTransducerModelConfig, Wave};
use vox_runtime::cuda::{
    checked_asset,
    model_assets::{manifest_asset, PARAKEET_MANIFEST},
    provider, require_gpu, verify_placement, write_reply, Reply, STARTUP_MARKER,
};

use crate::{Error, Result, MAX_WINDOW_SAMPLES, SAMPLE_RATE};

use super::{valid_result, Recognition};

const CUDA_ARENA_BYTES: u64 = 2304 * 1024 * 1024;
const WAV_SHA256: &str = "148b936b43ce7c546a866e64da059f0458aee2d65e617f16e9d94f06e8d99ed6";
const WARMUP_TEXT: &str =
    "ask not what your country can do for you ask what you can do for your country";
fn model_error(error: io::Error) -> Error {
    Error::Model(error.to_string())
}

fn model_asset(directory: &Path, filename: &str) -> Result<String> {
    manifest_asset(PARAKEET_MANIFEST, filename)
        .verify(directory)
        .map_err(model_error)
}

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
            pcm.chunks_exact(4)
                .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap())),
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

fn load(directory: &Path, warmup: &Path, device: u32, startup: &Path) -> Result<OfflineRecognizer> {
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

fn serving_warmup_window(speech: &[f32]) -> Result<Vec<f32>> {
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

fn recognize(recognizer: &OfflineRecognizer, audio: &[f32]) -> Result<Recognition> {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn window(samples: &[f32]) -> Vec<u8> {
        let mut bytes = (samples.len() as u32).to_le_bytes().to_vec();
        bytes.extend(samples.iter().flat_map(|sample| sample.to_le_bytes()));
        bytes
    }

    #[test]
    fn a_window_that_cannot_be_transcribed_is_rejected_and_the_worker_keeps_serving() {
        let mut requests = window(&[f32::NAN]);
        requests.extend(window(&[0.25]));
        let mut output = Vec::new();

        serve(&mut requests.as_slice(), &mut output, |audio| {
            if audio[0].is_nan() {
                Err(Error::InvalidAudio("non-finite sample sent to Parakeet"))
            } else {
                Ok(Recognition {
                    text: "hello".into(),
                    tokens: vec!["hello".into()],
                    offsets: vec![0],
                    durations: Vec::new(),
                })
            }
        })
        .unwrap();

        let output = String::from_utf8(output).unwrap();
        let mut replies = output.lines();
        assert_eq!(
            replies.next(),
            Some(r#"{"status":"rejected","reason":"non-finite sample sent to Parakeet"}"#)
        );
        assert_eq!(
            replies.next(),
            Some(
                r#"{"status":"output","output":{"text":"hello","tokens":["hello"],"offsets":[0]}}"#
            )
        );
        assert_eq!(replies.next(), None);
    }

    #[test]
    fn an_engine_failure_ends_the_worker() {
        let mut output = Vec::new();
        let result = serve(&mut window(&[0.25]).as_slice(), &mut output, |_| {
            Err(Error::Model("Parakeet returned no result".into()))
        });
        assert!(matches!(result, Err(Error::Model(_))));
        assert!(output.is_empty());
    }

    #[test]
    fn an_invalid_window_size_ends_the_worker() {
        let mut output = Vec::new();
        let result = serve(&mut window(&[]).as_slice(), &mut output, |_| {
            unreachable!("an empty window is never transcribed")
        });
        assert!(matches!(result, Err(Error::InvalidAudio(_))));
        assert!(output.is_empty());
    }

    #[test]
    fn serving_checks_the_largest_supported_decode_without_altering_speech() {
        let speech = &[0.25, -0.5, 0.125];
        let window = serving_warmup_window(speech).unwrap();
        assert_eq!(window.len(), MAX_WINDOW_SAMPLES);
        assert_eq!(&window[..speech.len()], speech);
        assert!(window[speech.len()..].iter().all(|&sample| sample == 0.0));
    }

    #[test]
    fn invalid_warmup_cannot_mark_the_worker_ready() {
        assert!(serving_warmup_window(&[]).is_err());
        assert!(serving_warmup_window(&vec![0.1; MAX_WINDOW_SAMPLES + 1]).is_err());
    }
}
