//! Settings of `vox serve`: its flags joined with the server's environment
//! variables, all checked before any listener binds or model starts.

use std::{
    error::Error,
    fs, io,
    path::{Path, PathBuf},
};

use vox_tts::ChatterboxConfig;

use super::{cli::Serve, cli::ServeArgs, rtc, Environment};

const CHATTERBOX_WORKER: &str = "/usr/local/bin/vox-chatterbox-cuda-worker";
const BUNDLED_DEFAULT_VOICE: &str = "default-voice.wav";
const SPEECH_CONTEXT_MODELS: &str = "speech-context";

/// Everything `vox serve` runs with.
pub struct Server {
    /// Listen addresses, model directory and preloads from the flags.
    pub flags: Serve,
    /// Largest accepted upload in bytes (`VOX_MAX_UPLOAD_BYTES`).
    pub upload_limit: usize,
    /// The trimmed `VOX_API_KEY`; `None` when unset or blank.
    pub api_key: Option<String>,
    /// Allowed browser origins (`VOX_CORS_ORIGINS`), possibly empty.
    pub cors_origins: String,
    /// Saved-voice directory; `None` when voice storage is off.
    pub voice_directory: Option<PathBuf>,
    /// Chatterbox, when a reference voice or voice storage needs it.
    pub chatterbox: Option<Chatterbox>,
    /// The directory of the speech-context models, when the models directory
    /// has them.
    pub speech_context: Option<PathBuf>,
    /// The annotation analyzer bridge, when configured.
    pub annotation: Option<Bridge>,
    /// RTC network settings.
    pub rtc: vox::rtc::Settings,
    /// Logs conversation interruption evidence
    /// (`VOX_LIVE_GRPC_TRACE_EVIDENCE=1`).
    pub trace_interruptions: bool,
}

/// The Python annotation analyzer: the interpreter and the bridge script it
/// runs.
pub struct Bridge {
    /// The Python interpreter.
    pub python: PathBuf,
    /// The bridge script.
    pub script: PathBuf,
}

/// Chatterbox's worker settings and its default reference voice.
pub struct Chatterbox {
    /// Worker, model directory, idle unload and memory headroom.
    pub config: ChatterboxConfig,
    /// WAV file of the default reference voice: `VOX_CHATTERBOX_REFERENCE_WAV`,
    /// otherwise the bundle's `chatterbox/default-voice.wav` when present.
    pub reference_wav: Option<PathBuf>,
}

impl Server {
    /// Resolves the `serve` flags and the server's environment variables.
    ///
    /// A missing `$VOX_HOME` is created when voice storage uses it. Fails for
    /// invalid flags or values (including the upload limit, CORS origins and
    /// TURN credentials, which the HTTP and RTC owners check), for annotation
    /// settings given by halves, and for a non-loopback listen address or
    /// voice directory without an API key.
    pub fn read(args: ServeArgs, environment: &Environment) -> Result<Self, Box<dyn Error>> {
        let listed_preload = environment.text("VOX_PRELOAD")?.unwrap_or_default();
        let flags = args.resolve(&listed_preload)?;
        let upload_limit = match environment.text("VOX_MAX_UPLOAD_BYTES")? {
            Some(value) => vox::http::parse_upload_limit(&value)?,
            None => vox::http::DEFAULT_UPLOAD_BYTES,
        };
        let api_key = vox::auth::configured_key(environment.text("VOX_API_KEY")?.as_deref())
            .map(str::to_owned);
        let annotation = annotation(environment)?;
        if !flags.http.ip().is_loopback() && api_key.is_none() {
            return Err("VOX_API_KEY is required for a non-loopback listen address".into());
        }
        let voice_directory = voice_directory(environment, api_key.as_deref())?;
        let speech_context = speech_context(&flags.models)?;
        let cors_origins = environment.unicode("VOX_CORS_ORIGINS").unwrap_or_default();
        vox::http::check_cors_origins(&cors_origins)?;
        let chatterbox = chatterbox(environment, &flags, voice_directory.is_some())?;
        Ok(Self {
            upload_limit,
            api_key,
            cors_origins,
            voice_directory,
            chatterbox,
            speech_context,
            annotation,
            rtc: rtc::settings(environment)?,
            trace_interruptions: environment.flag("VOX_LIVE_GRPC_TRACE_EVIDENCE"),
            flags,
        })
    }
}

fn annotation(environment: &Environment) -> Result<Option<Bridge>, Box<dyn Error>> {
    match (
        environment.os("VOX_ANNOTATION_PYTHON"),
        environment.os("VOX_ANNOTATION_BRIDGE"),
    ) {
        (Some(python), Some(script)) => Ok(Some(Bridge {
            python: python.into(),
            script: script.into(),
        })),
        (None, None) => Ok(None),
        _ => Err(
            "VOX_ANNOTATION_PYTHON and VOX_ANNOTATION_BRIDGE must be configured together".into(),
        ),
    }
}

/// The speech-context models directory, which runs speech context whenever
/// the models directory holds it. Fails when the entry exists but is not a
/// directory or cannot be inspected.
fn speech_context(models: &Path) -> Result<Option<PathBuf>, Box<dyn Error>> {
    let directory = models.join(SPEECH_CONTEXT_MODELS);
    match fs::metadata(&directory) {
        Ok(metadata) if metadata.is_dir() => Ok(Some(directory)),
        Ok(_) => Err(format!("{} is not a directory", directory.display()).into()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(format!("{}: {error}", directory.display()).into()),
    }
}

/// Saved-voice directory, as in Python Vox: `VOX_VOICE_DIRECTORY`, otherwise
/// `$VOX_HOME/voices` (default `~/.vox/voices`). Voice storage needs an API
/// key, so without one the default directory is not used and an explicit
/// `VOX_VOICE_DIRECTORY` is an error. A missing `$VOX_HOME` is created.
fn voice_directory(
    environment: &Environment,
    api_key: Option<&str>,
) -> Result<Option<PathBuf>, Box<dyn Error>> {
    if let Some(directory) = environment.os("VOX_VOICE_DIRECTORY") {
        vox::auth::check_voice_storage_key(api_key)?;
        return Ok(Some(directory.into()));
    }
    if api_key.is_none() {
        return Ok(None);
    }
    let home = environment
        .os("VOX_HOME")
        .map(PathBuf::from)
        .or_else(|| {
            environment
                .os("HOME")
                .map(|home| PathBuf::from(home).join(".vox"))
        })
        .ok_or("Set VOX_HOME or HOME to locate stored voices")?;
    std::fs::create_dir_all(&home)?;
    Ok(Some(home.join("voices")))
}

/// Chatterbox runs when a reference voice is configured or voice storage
/// needs it; only then are its memory settings read.
fn chatterbox(
    environment: &Environment,
    flags: &Serve,
    voice_storage: bool,
) -> Result<Option<Chatterbox>, vox_tts::Error> {
    let model_directory = flags.models.join("chatterbox");
    let reference_wav = environment
        .os("VOX_CHATTERBOX_REFERENCE_WAV")
        .map(PathBuf::from)
        .or_else(|| bundled_default_voice(&model_directory));
    if reference_wav.is_none() && !voice_storage {
        return Ok(None);
    }
    let mut config = ChatterboxConfig::new(PathBuf::from(CHATTERBOX_WORKER), model_directory, 0);
    config.idle_timeout = flags.chatterbox_idle;
    if let Some(value) = memory_setting(environment, "VOX_CHATTERBOX_MIN_FREE_VRAM_MIB")? {
        config.minimum_free_vram_mib = value;
    }
    if let Some(value) = memory_setting(environment, "VOX_CHATTERBOX_MIN_FREE_RAM_MIB")? {
        config.minimum_free_ram_mib = value;
    }
    Ok(Some(Chatterbox {
        config,
        reference_wav,
    }))
}

/// The default voice shipped with the bundled Chatterbox model, if the model
/// directory contains it.
fn bundled_default_voice(model_directory: &Path) -> Option<PathBuf> {
    let voice = model_directory.join(BUNDLED_DEFAULT_VOICE);
    voice.is_file().then_some(voice)
}

fn memory_setting(environment: &Environment, name: &str) -> Result<Option<u64>, vox_tts::Error> {
    match environment.text(name) {
        Ok(Some(value)) => value
            .parse()
            .map(Some)
            .map_err(|_| vox_tts::Error::Invalid("Chatterbox memory settings must be integers")),
        Ok(None) => Ok(None),
        Err(_) => Err(vox_tts::Error::Invalid("Invalid Chatterbox memory setting")),
    }
}

#[cfg(test)]
mod tests;
