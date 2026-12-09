use std::{
    env, fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use chatterbox_rs::{
    ChatterboxTurbo, GenerateOptions, LoadOptions, config, default_environment,
    ort::{logging::LogLevel, session::builder::SessionBuilder},
};
use vox_chatterbox_probe::{Result, cases, ms, record, require_gpu};

fn main() -> Result<()> {
    require_gpu()?;
    let args: Vec<_> = env::args_os().skip(1).map(PathBuf::from).collect();
    let [models, reference, output] = args.as_slice() else {
        return Err("usage: chatterbox <model-dir> <reference-wav> <output-dir>".into());
    };
    fs::create_dir_all(output)?;
    *config::ONNX_DIR
        .write()
        .map_err(|_| "ONNX path lock poisoned")? = models.join("onnx");
    *config::TOKENIZER_PATH
        .write()
        .map_err(|_| "tokenizer path lock poisoned")? = models.join("tokenizer.json");
    let environment = default_environment()?;
    let mut options = LoadOptions::cuda_with_environment(&environment, 0)?;
    let placement = env::var_os("VOX_CHATTERBOX_PLACEMENT").is_some();
    if placement {
        options.speech_encoder_session_builder = trace(
            options.speech_encoder_session_builder.take(),
            "speech_encoder",
        )?;
        options.token_embedder_session_builder = trace(
            options.token_embedder_session_builder.take(),
            "token_embedder",
        )?;
        options.language_model_session_builder = trace(
            options.language_model_session_builder.take(),
            "language_model",
        )?;
        options.conditional_decoder_session_builder = trace(
            options.conditional_decoder_session_builder.take(),
            "conditional_decoder",
        )?;
    }
    let started = Instant::now();
    let mut model = ChatterboxTurbo::load_with_environment_and_options(&environment, options)?;
    println!(
        "{}",
        serde_json::json!({"arm": "chatterbox", "model_load_ms": ms(started.elapsed())})
    );
    let reference = read_reference(reference)?;
    for (run, case, text) in cases() {
        let started = Instant::now();
        let audio = model.generate(text, reference.clone(), GenerateOptions::default())?;
        let elapsed = started.elapsed();
        record("chatterbox", output, run, case, elapsed, elapsed, &audio)?;
        if placement {
            break;
        }
    }
    Ok(())
}

fn read_reference(path: &Path) -> Result<Vec<u8>> {
    if fs::metadata(path)?.len() > 512 * 1024 {
        return Err("probe requires a reference WAV no larger than 512 KiB".into());
    }
    Ok(fs::read(path)?)
}

fn trace(builder: Option<SessionBuilder>, stage: &str) -> Result<Option<SessionBuilder>> {
    let builder = builder
        .ok_or("missing session builder")?
        .with_logger(Arc::new(move_placement_logger(stage)))
        .map_err(ort::Error::<()>::from)?
        .with_log_id(stage)
        .map_err(ort::Error::<()>::from)?
        .with_log_level(LogLevel::Verbose)
        .map_err(ort::Error::<()>::from)?
        .with_log_verbosity(1)
        .map_err(ort::Error::<()>::from)?;
    Ok(Some(builder))
}

fn move_placement_logger(
    stage: &str,
) -> impl Fn(LogLevel, &str, &str, &str, &str) + Send + Sync + 'static {
    let stage = stage.to_owned();
    move |_, _, _, _, message| {
        if message.contains("nodes placed on") || message.contains("Node(s) placed on") {
            eprintln!("placement {stage} {message}");
        } else if message.trim_start().starts_with("MatMul")
            || message.trim_start().starts_with("GroupQueryAttention")
        {
            eprintln!("placement {stage} {message}");
        }
    }
}
