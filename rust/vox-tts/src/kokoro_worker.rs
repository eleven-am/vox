use std::{
    env,
    io::{self, BufRead, Read, Write},
    path::Path,
};

use sherpa_onnx::{
    GenerationConfig, OfflineTts, OfflineTtsConfig, OfflineTtsKokoroModelConfig,
    OfflineTtsModelConfig,
};
use vox_runtime::cuda::{
    model_assets::{manifest_asset, KOKORO_MANIFEST},
    provider, require_gpu, verify_placement, write_reply, Reply, STARTUP_MARKER,
};

use crate::{Error, Result};

use crate::worker_support::{model_error, valid_pcm};

use super::{split_ipa, KokoroPiece, MAX_IPA, MAX_PCM_SAMPLES, PRESETS, SAMPLE_RATE};

const CUDA_ARENA_BYTES: u64 = 1024 * 1024 * 1024;
const MAX_COMMAND_BYTES: u64 = 8192;
const WARMUP_IPA: &str = "həlˈoʊ wˈɜːld";

pub fn run_kokoro_worker() -> Result<()> {
    let mut output = io::stdout().lock();
    let result = run(&mut io::stdin().lock(), &mut output);
    if let Err(error) = &result {
        let _ = write_reply(
            &mut output,
            &Reply::<usize>::Failed {
                reason: error.to_string(),
            },
        );
    }
    result
}

fn run(input: &mut impl BufRead, output: &mut impl Write) -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [directory, device, startup] = args.as_slice() else {
        return Err(Error::Invalid(
            "expected Kokoro directory, CUDA device, and a private startup directory",
        ));
    };
    let device = device
        .to_str()
        .and_then(|value| value.parse::<u32>().ok())
        .ok_or(Error::Invalid("expected a nonnegative CUDA device ordinal"))?;
    let engine = load(Path::new(directory), device, Path::new(startup))?;
    eprintln!("{STARTUP_MARKER}");
    write_reply(output, &Reply::<usize>::Ready).map_err(model_error)?;
    serve(input, output, |piece| synthesize(&engine, piece))
}

/// Answers Kokoro pieces read from `input` until it closes.
///
/// Each request line holds one [`KokoroPiece`]. A piece that is invalid or
/// renders unusable audio is answered with [`Reply::Rejected`] and the worker
/// keeps serving. An engine failure, a malformed or oversized request line, or
/// a failed write ends the loop with an error, which the caller reports as
/// [`Reply::Failed`] before the worker exits.
fn serve(
    input: &mut impl BufRead,
    output: &mut impl Write,
    mut render: impl FnMut(&KokoroPiece) -> Result<Vec<f32>>,
) -> Result<()> {
    let mut bytes = Vec::new();
    let mut reply = Vec::new();
    loop {
        bytes.clear();
        let count = Read::take(&mut *input, MAX_COMMAND_BYTES + 1)
            .read_until(b'\n', &mut bytes)
            .map_err(model_error)?;
        if count == 0 {
            return Ok(());
        }
        if count as u64 > MAX_COMMAND_BYTES || bytes.last() != Some(&b'\n') {
            return Err(Error::Invalid(
                "incomplete or oversized Kokoro worker request",
            ));
        }
        let rendered = serde_json::from_slice::<KokoroPiece>(&bytes)
            .map_err(|error| Error::Rejected(error.to_string()))
            .and_then(|piece| render(&piece));
        let samples = match rendered {
            Ok(samples) => samples,
            Err(error) => {
                let reason = rejection_reason(error)?;
                write_reply(output, &Reply::<usize>::Rejected { reason }).map_err(model_error)?;
                continue;
            }
        };
        write_reply(
            output,
            &Reply::Output {
                output: samples.len(),
            },
        )
        .map_err(model_error)?;
        reply.clear();
        reply.extend(samples.iter().flat_map(|sample| sample.to_le_bytes()));
        output.write_all(&reply).map_err(model_error)?;
        output.flush().map_err(model_error)?;
    }
}

fn model_asset(directory: &Path, filename: &str) -> Result<String> {
    manifest_asset(KOKORO_MANIFEST, filename)
        .verify(directory)
        .map_err(model_error)
}

fn load(directory: &Path, device: u32, startup: &Path) -> Result<OfflineTts> {
    require_gpu().map_err(model_error)?;
    let model = OfflineTtsKokoroModelConfig {
        model: Some(model_asset(directory, "model.onnx")?),
        voices: Some(model_asset(directory, "voices.bin")?),
        tokens: Some(model_asset(directory, "tokens.txt")?),
        ..Default::default()
    };
    let mut config = OfflineTtsConfig {
        model: OfflineTtsModelConfig {
            kokoro: model,
            num_threads: 2,
            ..Default::default()
        },
        max_num_sentences: 1,
        ..Default::default()
    };
    let warmup = split_ipa(WARMUP_IPA, 3, 1.0)?
        .pop()
        .ok_or_else(|| Error::Model("invalid Kokoro warm-up".into()))?;
    {
        config.model.provider =
            Some(provider(startup, device, CUDA_ARENA_BYTES, true).map_err(model_error)?);
        let engine = create(&config)?;
        synthesize(&engine, &warmup)?;
    }
    verify_placement(startup, 1).map_err(model_error)?;
    config.model.provider =
        Some(provider(startup, device, CUDA_ARENA_BYTES, false).map_err(model_error)?);
    let engine = create(&config)?;
    synthesize(&engine, &warmup)?;
    Ok(engine)
}

/// Returns the reason to reject one piece with, or `error` itself when it is
/// an engine failure that must end the worker.
fn rejection_reason(error: Error) -> Result<String> {
    match error {
        Error::Rejected(reason) => Ok(reason),
        Error::Invalid(reason) => Ok(reason.into()),
        error => Err(error),
    }
}

fn create(config: &OfflineTtsConfig) -> Result<OfflineTts> {
    let tts =
        OfflineTts::create(config).ok_or_else(|| Error::Model("could not load Kokoro".into()))?;
    let speakers = PRESETS
        .iter()
        .map(|preset| preset.speaker + 1)
        .max()
        .unwrap_or(0);
    if tts.sample_rate() != SAMPLE_RATE as i32 || tts.num_speakers() < speakers {
        return Err(Error::Model(
            "unexpected Kokoro sample rate or speaker table".into(),
        ));
    }
    Ok(tts)
}

fn synthesize(engine: &OfflineTts, piece: &KokoroPiece) -> Result<Vec<f32>> {
    if !PRESETS.iter().any(|preset| preset.speaker == piece.speaker)
        || !(0.5..=2.0).contains(&piece.speed)
        || !(1..=MAX_IPA).contains(&piece.phonemes.chars().count())
        || piece.phonemes.contains('\0')
    {
        return Err(Error::Invalid("invalid Kokoro inference piece"));
    }
    let config = GenerationConfig {
        sid: piece.speaker,
        speed: piece.speed,
        phoneme_codepoints: Some(vec![piece
            .phonemes
            .chars()
            .map(|symbol| symbol as i32)
            .collect()]),
        ..Default::default()
    };
    let audio = engine.generate_with_config("", &config, None::<fn(&[f32], f32) -> bool>);
    rendered_samples(
        audio
            .as_ref()
            .map(|audio| (audio.sample_rate(), audio.samples())),
    )
}

/// Accepts the engine's output for one piece as `(sample rate, samples)`.
///
/// The engine returns nothing when the piece yields no audio. That, audio at
/// another rate, and silent or invalid samples are answers about this piece,
/// so they reject it with [`Error::Rejected`].
fn rendered_samples(audio: Option<(i32, &[f32])>) -> Result<Vec<f32>> {
    match audio {
        None => Err(Error::Rejected("Kokoro returned no audio".into())),
        Some((rate, samples))
            if rate == SAMPLE_RATE as i32 && valid_pcm(samples, MAX_PCM_SAMPLES) =>
        {
            Ok(samples.to_vec())
        }
        Some(_) => Err(Error::Rejected(
            "Kokoro returned silent or invalid audio".into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_piece_that_cannot_be_rendered_is_rejected_and_the_worker_keeps_serving() {
        let requests = concat!(
            r#"{"speaker":0,"speed":1.0,"phonemes":"silent"}"#,
            "\n",
            r#"{"speaker":0,"speed":1.0,"phonemes":"spoken"}"#,
            "\n",
        );
        let mut output = Vec::new();

        serve(&mut requests.as_bytes(), &mut output, |piece| {
            if piece.phonemes == "silent" {
                Err(Error::Rejected(
                    "Kokoro returned silent or invalid audio".into(),
                ))
            } else {
                Ok(vec![0.25, -0.25])
            }
        })
        .unwrap();

        let mut expected =
            br#"{"status":"rejected","reason":"Kokoro returned silent or invalid audio"}"#.to_vec();
        expected.extend(b"\n{\"status\":\"output\",\"output\":2}\n");
        expected.extend(
            [0.25f32, -0.25]
                .iter()
                .flat_map(|sample| sample.to_le_bytes()),
        );
        assert_eq!(output, expected);
    }

    #[test]
    fn a_piece_without_audio_is_rejected_and_the_worker_keeps_serving() {
        let requests = concat!(
            r#"{"speaker":0,"speed":1.0,"phonemes":"empty"}"#,
            "\n",
            r#"{"speaker":0,"speed":1.0,"phonemes":"spoken"}"#,
            "\n",
        );
        let mut output = Vec::new();
        serve(&mut requests.as_bytes(), &mut output, |piece| {
            if piece.phonemes == "empty" {
                rendered_samples(None)
            } else {
                rendered_samples(Some((SAMPLE_RATE as i32, &[0.25, -0.25])))
            }
        })
        .unwrap();
        let mut expected = br#"{"status":"rejected","reason":"Kokoro returned no audio"}"#.to_vec();
        expected.extend(b"\n{\"status\":\"output\",\"output\":2}\n");
        expected.extend(
            [0.25f32, -0.25]
                .iter()
                .flat_map(|sample| sample.to_le_bytes()),
        );
        assert_eq!(output, expected);
    }

    #[test]
    fn an_engine_failure_ends_the_worker() {
        let requests = concat!(r#"{"speaker":0,"speed":1.0,"phonemes":"spoken"}"#, "\n");
        let mut output = Vec::new();
        let result = serve(&mut requests.as_bytes(), &mut output, |_| {
            Err(Error::Model("Kokoro could not run the model".into()))
        });
        assert!(matches!(result, Err(Error::Model(_))));
        assert!(output.is_empty());
    }

    #[test]
    fn a_malformed_request_line_ends_the_worker() {
        let mut output = Vec::new();
        let result = serve(&mut "no newline".as_bytes(), &mut output, |_| {
            Ok(vec![0.25])
        });
        assert!(matches!(result, Err(Error::Invalid(_))));
        assert!(output.is_empty());
    }
}
