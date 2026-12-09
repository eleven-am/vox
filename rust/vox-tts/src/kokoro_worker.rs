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
    checked_asset, provider, require_gpu, verify_placement, write_reply, Reply, STARTUP_MARKER,
};

use crate::{Error, Result};

use crate::worker_support::{model_error, valid_pcm};

use super::{split_ipa, KokoroPiece, ENGLISH_VOICES, MAX_IPA, MAX_PCM_SAMPLES, SAMPLE_RATE};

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
        let piece: KokoroPiece =
            serde_json::from_slice(&bytes).map_err(|error| Error::Model(error.to_string()))?;
        let audio = synthesize(&engine, &piece)?;
        write_reply(
            output,
            &Reply::Output {
                output: audio.samples().len(),
            },
        )
        .map_err(model_error)?;
        reply.clear();
        reply.extend(
            audio
                .samples()
                .iter()
                .flat_map(|sample| sample.to_le_bytes()),
        );
        output.write_all(&reply).map_err(model_error)?;
        output.flush().map_err(model_error)?;
    }
}

fn load(directory: &Path, device: u32, startup: &Path) -> Result<OfflineTts> {
    require_gpu().map_err(model_error)?;
    let model = OfflineTtsKokoroModelConfig {
        model: Some(
            checked_asset(
                &directory.join("model.onnx"),
                "b40f62b166ac8164b0627ef48a0b358eda0985e272fb03ef5252e7206305da11",
            )
            .map_err(model_error)?,
        ),
        voices: Some(
            checked_asset(
                &directory.join("voices.bin"),
                "1c5a5b983d3d50d8586d437a51f3faa2da7919ce76a013c081e65671a3447c29",
            )
            .map_err(model_error)?,
        ),
        tokens: Some(
            checked_asset(
                &directory.join("tokens.txt"),
                "6ebb6bb288f20f3ae8d004d3c2ca27697da27c037d75e81a60e2a6a663f95425",
            )
            .map_err(model_error)?,
        ),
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

fn create(config: &OfflineTtsConfig) -> Result<OfflineTts> {
    let tts =
        OfflineTts::create(config).ok_or_else(|| Error::Model("could not load Kokoro".into()))?;
    if tts.sample_rate() != SAMPLE_RATE as i32 || tts.num_speakers() < ENGLISH_VOICES.len() as i32 {
        return Err(Error::Model(
            "unexpected Kokoro sample rate or speaker table".into(),
        ));
    }
    Ok(tts)
}

fn synthesize(engine: &OfflineTts, piece: &KokoroPiece) -> Result<sherpa_onnx::GeneratedAudio> {
    if !(0..ENGLISH_VOICES.len() as i32).contains(&piece.speaker)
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
    let audio = engine
        .generate_with_config("", &config, None::<fn(&[f32], f32) -> bool>)
        .ok_or_else(|| Error::Model("Kokoro returned no audio".into()))?;
    if audio.sample_rate() != SAMPLE_RATE as i32 || !valid_pcm(audio.samples(), MAX_PCM_SAMPLES) {
        return Err(Error::Model(
            "Kokoro returned silent or invalid audio".into(),
        ));
    }
    Ok(audio)
}
