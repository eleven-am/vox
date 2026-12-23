use std::{
    env,
    error::Error,
    ffi::OsStr,
    net::SocketAddr,
    path::{Path, PathBuf},
    process::ExitCode,
    sync::Arc,
};

use vox::ChatterboxVoice;
use vox_tts::{read_reference_wav, ChatterboxConfig};

const BUNDLED_MODELS: &str = "/opt/vox/models";
const SILERO: &str = "/usr/local/share/vox-stt/silero_vad.onnx";
const DEFAULT_HTTP_LISTEN: &str = "127.0.0.1:11435";

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

async fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    match args.as_slice() {
        [operation, source, destination, consent] if operation == "import-python-voices" && consent == "--consent-attested" => {
            let count = vox::import_python_voices(Path::new(source), Path::new(destination), true).await?;
            println!("Imported {count} saved voices.");
            Ok(())
        }
        [operation, parakeet, warmup, silero, kokoro] if operation == "check-models" => {
            let vox = start_models(parakeet, warmup, silero, kokoro, None, None)?;
            println!("Parakeet and {} ready", vox.kokoro().capabilities().model);
            vox.shutdown().await;
            Ok(())
        }
        [operation, parakeet, warmup, silero, kokoro, smart_turn, listen] if operation == "serve" => {
            serve(listen, Path::new(smart_turn), || {
                start_models(parakeet, warmup, silero, kokoro, None, None)
            }).await
        }
        [operation, listen] if operation == "serve-bundled" => {
            let models = Path::new(BUNDLED_MODELS);
            let parakeet = models.join("parakeet");
            serve(listen, &models.join("smart-turn.onnx"), || {
                let directory = env::var_os("VOX_VOICE_DIRECTORY").map(PathBuf::from);
                let chatterbox = configured_chatterbox(models, directory.is_some())?;
                start_models(
                    parakeet.as_os_str(),
                    parakeet.join("source.wav").as_os_str(),
                    OsStr::new(SILERO),
                    models.join("kokoro").as_os_str(),
                    chatterbox,
                    directory.as_deref(),
                )
            }).await
        }
        _ => Err("Usage: vox check-models <parakeet-dir> <warmup-wav> <silero-onnx> <kokoro-dir>\n       vox serve <parakeet-dir> <warmup-wav> <silero-onnx> <kokoro-dir> <smart-turn-onnx> <listen-address>\n       vox serve-bundled <listen-address>\n       vox import-python-voices <snapshot-voices-dir> <rust-voice-dir> --consent-attested".into()),
    }
}

async fn serve(
    listen: &OsStr,
    smart_turn: &Path,
    start: impl FnOnce() -> Result<vox::Vox, Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    let listen: SocketAddr = listen.to_str().ok_or("invalid listen address")?.parse()?;
    let http_listen: SocketAddr = match env::var("VOX_HTTP_LISTEN") {
        Ok(value) => value.parse()?,
        Err(env::VarError::NotPresent) => DEFAULT_HTTP_LISTEN.parse()?,
        Err(error) => return Err(error.into()),
    };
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
    if env::var_os("VOX_VOICE_DIRECTORY").is_some() && key.is_none() {
        return Err("VOX_API_KEY is required for voice storage".into());
    }
    if (!listen.ip().is_loopback() || !http_listen.ip().is_loopback()) && key.is_none() {
        return Err("VOX_API_KEY is required for a non-loopback listen address".into());
    }
    let http_listener = tokio::net::TcpListener::bind(http_listen).await?;
    let grpc_listener = tokio::net::TcpListener::bind(listen).await?;
    let smart_turn = vox_stt::SmartTurn::load(smart_turn)?;
    smart_turn.warm().await?;
    let mut vox = start()?;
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
    let vox = Arc::new(vox);
    let rtc = vox::rtc::Rtc::from_env(vox.clone(), smart_turn.clone())?;
    let app = vox::http::with_request_policy(
        vox::http::router(vox.clone(), key.clone(), upload_limit)?
            .merge(rtc.router(key.clone()).await?),
        &env::var("VOX_CORS_ORIGINS").unwrap_or_default(),
    )?;
    let grpc = async {
        vox::grpc::serve_with_rtc_upload_limit(
            vox.clone(),
            smart_turn,
            rtc,
            grpc_listener,
            key,
            upload_limit,
        )
        .await?;
        Ok::<(), Box<dyn Error>>(())
    };
    let http = async {
        axum::serve(http_listener, app).await?;
        Ok::<(), Box<dyn Error>>(())
    };
    let result = tokio::try_join!(grpc, http).map(|_| ());
    vox.shutdown().await;
    result
}

fn configured_chatterbox(
    models: &Path,
    voice_storage: bool,
) -> Result<Option<ChatterboxVoice>, vox_tts::Error> {
    if env::var_os("VOX_POCKET_REFERENCE_WAV").is_some()
        && env::var_os("VOX_CHATTERBOX_REFERENCE_WAV").is_none()
    {
        return Err(vox_tts::Error::Invalid(
            "set VOX_CHATTERBOX_REFERENCE_WAV to select a Chatterbox reference",
        ));
    }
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
    if let Some(value) = chatterbox_setting("VOX_CHATTERBOX_MIN_FREE_VRAM_MIB")? {
        config.minimum_free_vram_mib = value;
    }
    if let Some(value) = chatterbox_setting("VOX_CHATTERBOX_MIN_FREE_RAM_MIB")? {
        config.minimum_free_ram_mib = value;
    }
    if let Some(value) = chatterbox_setting("VOX_CHATTERBOX_IDLE_SECONDS")? {
        config.idle_timeout = std::time::Duration::from_secs(value);
    }
    Ok(Some(ChatterboxVoice { config, reference }))
}

fn chatterbox_setting(name: &str) -> Result<Option<u64>, vox_tts::Error> {
    match env::var(name) {
        Ok(value) => value.parse().map(Some).map_err(|_| {
            vox_tts::Error::Invalid("Chatterbox memory and idle settings must be integers")
        }),
        Err(env::VarError::NotPresent) => Ok(None),
        Err(_) => Err(vox_tts::Error::Invalid(
            "Invalid Chatterbox memory or idle setting",
        )),
    }
}
fn start_models(
    parakeet: &OsStr,
    warmup: &OsStr,
    silero: &OsStr,
    kokoro: &OsStr,
    chatterbox: Option<ChatterboxVoice>,
    voices: Option<&Path>,
) -> Result<vox::Vox, Box<dyn Error>> {
    let stt = vox_stt::Config {
        cuda_worker: PathBuf::from("/usr/local/bin/vox-stt-cuda-worker"),
        cuda_device: 0,
        parakeet_directory: PathBuf::from(parakeet),
        silero_model: PathBuf::from(silero),
        cuda_warmup_wav: PathBuf::from(warmup),
        limits: vox_stt::Limits::default(),
    };
    let tts = vox_tts::KokoroConfig {
        cuda_worker: PathBuf::from("/usr/local/bin/vox-kokoro-cuda-worker"),
        cuda_device: 0,
        model_directory: PathBuf::from(kokoro),
    };
    Ok(vox::Vox::start_with_voice_storage(
        stt, tts, chatterbox, voices,
    )?)
}
