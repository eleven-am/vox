//! The `vox` binary: serves the bundled speech models over HTTP and gRPC,
//! checks model assets, and imports Python Vox voices.

use std::{
    env,
    error::Error,
    path::{Path, PathBuf},
    process::ExitCode,
    sync::Arc,
    time::Duration,
};

use clap::Parser;
use vox::ChatterboxVoice;
use vox_tts::{read_reference_wav, ChatterboxConfig};

mod cli;

use cli::{Cli, Command, Serve};

const SILERO: &str = "/usr/local/share/vox-stt/silero_vad.onnx";

#[tokio::main]
async fn main() -> ExitCode {
    match run(Cli::parse()).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

async fn run(cli: Cli) -> Result<(), Box<dyn Error>> {
    vox::logging::init()?;
    match cli.command {
        Command::ImportPythonVoices {
            source,
            destination,
            consent_attested,
        } => {
            let count = vox::import_python_voices(&source, &destination, consent_attested).await?;
            println!("Imported {count} saved voices.");
            Ok(())
        }
        Command::CheckModels {
            parakeet,
            warmup_wav,
            silero,
            kokoro,
        } => {
            let vox = start_models(&parakeet, &warmup_wav, &silero, &kokoro, None, None)?;
            println!("Parakeet and {} ready", vox.kokoro().capabilities().model);
            vox.shutdown().await;
            Ok(())
        }
        Command::Serve(args) => {
            let listed_preload = match env::var("VOX_PRELOAD") {
                Ok(value) => value,
                Err(env::VarError::NotPresent) => String::new(),
                Err(error) => return Err(error.into()),
            };
            serve(args.resolve(&listed_preload)?).await
        }
    }
}

async fn serve(settings: Serve) -> Result<(), Box<dyn Error>> {
    let upload_limit = match env::var("VOX_MAX_UPLOAD_BYTES") {
        Ok(value) => value.parse()?,
        Err(env::VarError::NotPresent) => vox::http::DEFAULT_UPLOAD_BYTES,
        Err(error) => return Err(error.into()),
    };
    let key = match env::var("VOX_API_KEY") {
        Ok(value) => value,
        Err(env::VarError::NotPresent) => String::new(),
        Err(error) => return Err(error.into()),
    };
    let key = (!key.trim().is_empty()).then(|| key.trim().to_owned());
    let annotation = match (
        env::var_os("VOX_ANNOTATION_PYTHON"),
        env::var_os("VOX_ANNOTATION_BRIDGE"),
    ) {
        (Some(python), Some(bridge)) => Some((python, bridge)),
        (None, None) => None,
        _ => {
            return Err(
                "VOX_ANNOTATION_PYTHON and VOX_ANNOTATION_BRIDGE must be configured together"
                    .into(),
            )
        }
    };
    if !settings.http.ip().is_loopback() && key.is_none() {
        return Err("VOX_API_KEY is required for a non-loopback listen address".into());
    }
    let voices = voice_directory(key.is_some())?;
    let http_listener = tokio::net::TcpListener::bind(settings.http).await?;
    let grpc_listener = match settings.grpc {
        Some(address) => Some(tokio::net::TcpListener::bind(address).await?),
        None => None,
    };
    let models = &settings.models;
    let smart_turn = vox_stt::SmartTurn::load(&models.join("smart-turn.onnx"))?;
    smart_turn.warm().await?;
    let chatterbox = configured_chatterbox(models, voices.is_some(), settings.chatterbox_idle)?;
    let parakeet = models.join("parakeet");
    let mut vox = start_models(
        &parakeet,
        &parakeet.join("source.wav"),
        Path::new(SILERO),
        &models.join("kokoro"),
        chatterbox,
        voices.as_deref(),
    )?;
    if let Some(python) = env::var_os("VOX_SPEECH_CONTEXT_PYTHON") {
        let bridge = env::var_os("VOX_SPEECH_CONTEXT_BRIDGE")
            .ok_or("VOX_SPEECH_CONTEXT_BRIDGE is required when speech context is configured")?;
        vox.configure_speech_context(python.into(), bridge.into())
            .await?;
    }
    if let Some((python, bridge)) = annotation {
        vox.configure_annotation(python.into(), bridge.into())
            .await?;
    }
    for name in &settings.preload {
        if let Err(reason) = vox.preload(name) {
            tracing::warn!("Failed to preload {name}: {reason}");
        }
    }
    let vox = Arc::new(vox);
    let rtc = vox::rtc::Rtc::from_env(vox.clone(), smart_turn.clone())?;
    let app = vox::http::with_request_policy(
        vox::http::router(vox.clone(), key.clone(), upload_limit)?
            .merge(rtc.router(key.clone()).await?),
        &env::var("VOX_CORS_ORIGINS").unwrap_or_default(),
    )?;
    let shutdown = vox::shutdown::Shutdown::new();
    let signals = vox::shutdown::termination_signals()?;
    let grpc = async {
        if let Some(listener) = grpc_listener {
            tracing::info!("Serving gRPC on {}", listener.local_addr()?);
            vox::grpc::serve_with_rtc_upload_limit(
                vox.clone(),
                smart_turn,
                rtc,
                listener,
                key,
                upload_limit,
                shutdown.signal(),
            )
            .await?;
        }
        Ok::<(), Box<dyn Error>>(())
    };
    let http = async {
        tracing::info!("Serving HTTP on {}", http_listener.local_addr()?);
        axum::serve(http_listener, app)
            .with_graceful_shutdown(shutdown.signal().requested())
            .await?;
        Ok::<(), Box<dyn Error>>(())
    };
    let servers = async { tokio::try_join!(grpc, http).map(|_| ()) };
    let result = shutdown
        .run(servers, signals, vox::shutdown::DRAIN_DEADLINE)
        .await
        .unwrap_or(Ok(()));
    vox.shutdown().await;
    tracing::info!("Vox server stopped");
    result
}

/// Saved-voice directory, as in Python Vox: `VOX_VOICE_DIRECTORY`, otherwise
/// `$VOX_HOME/voices` (default `~/.vox/voices`). Voice storage needs an API
/// key, so without one the default directory is not used and an explicit
/// `VOX_VOICE_DIRECTORY` is an error. A missing `$VOX_HOME` is created.
fn voice_directory(has_key: bool) -> Result<Option<PathBuf>, Box<dyn Error>> {
    if let Some(directory) = env::var_os("VOX_VOICE_DIRECTORY") {
        if !has_key {
            return Err("VOX_API_KEY is required for voice storage".into());
        }
        return Ok(Some(directory.into()));
    }
    if !has_key {
        return Ok(None);
    }
    let home = env::var_os("VOX_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|home| PathBuf::from(home).join(".vox")))
        .ok_or("Set VOX_HOME or HOME to locate stored voices")?;
    std::fs::create_dir_all(&home)?;
    Ok(Some(home.join("voices")))
}

fn configured_chatterbox(
    models: &Path,
    voice_storage: bool,
    idle_timeout: Option<Duration>,
) -> Result<Option<ChatterboxVoice>, vox_tts::Error> {
    let reference = env::var_os("VOX_CHATTERBOX_REFERENCE_WAV")
        .map(|path| read_reference_wav(Path::new(&path)))
        .transpose()?;
    if reference.is_none() && !voice_storage {
        return Ok(None);
    }
    let mut config = ChatterboxConfig::new(
        PathBuf::from("/usr/local/bin/vox-chatterbox-cuda-worker"),
        models.join("chatterbox"),
        0,
    );
    config.idle_timeout = idle_timeout;
    if let Some(value) = chatterbox_setting("VOX_CHATTERBOX_MIN_FREE_VRAM_MIB")? {
        config.minimum_free_vram_mib = value;
    }
    if let Some(value) = chatterbox_setting("VOX_CHATTERBOX_MIN_FREE_RAM_MIB")? {
        config.minimum_free_ram_mib = value;
    }
    Ok(Some(ChatterboxVoice { config, reference }))
}

fn chatterbox_setting(name: &str) -> Result<Option<u64>, vox_tts::Error> {
    match env::var(name) {
        Ok(value) => value
            .parse()
            .map(Some)
            .map_err(|_| vox_tts::Error::Invalid("Chatterbox memory settings must be integers")),
        Err(env::VarError::NotPresent) => Ok(None),
        Err(_) => Err(vox_tts::Error::Invalid("Invalid Chatterbox memory setting")),
    }
}

fn start_models(
    parakeet: &Path,
    warmup: &Path,
    silero: &Path,
    kokoro: &Path,
    chatterbox: Option<ChatterboxVoice>,
    voices: Option<&Path>,
) -> Result<vox::Vox, Box<dyn Error>> {
    let stt = vox_stt::Config {
        cuda_worker: PathBuf::from("/usr/local/bin/vox-stt-cuda-worker"),
        cuda_device: 0,
        parakeet_directory: parakeet.into(),
        silero_model: silero.into(),
        cuda_warmup_wav: warmup.into(),
        limits: vox_stt::Limits::default(),
    };
    let tts = vox_tts::KokoroConfig {
        cuda_worker: PathBuf::from("/usr/local/bin/vox-kokoro-cuda-worker"),
        cuda_device: 0,
        model_directory: kokoro.into(),
    };
    Ok(vox::Vox::start_with_voice_storage(
        stt, tts, chatterbox, voices,
    )?)
}
