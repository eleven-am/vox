//! Settings of `vox serve`: its flags joined with the server's environment
//! variables, checked before any model starts.

use std::{error::Error, path::PathBuf};

use vox_tts::ChatterboxConfig;

use super::{cli::Serve, cli::ServeArgs, rtc, Environment};

const CHATTERBOX_WORKER: &str = "/usr/local/bin/vox-chatterbox-cuda-worker";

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
    /// The speech-context analyzer bridge, when configured.
    pub speech_context: Option<Bridge>,
    /// The annotation analyzer bridge, when configured.
    pub annotation: Option<Bridge>,
    /// RTC network settings.
    pub rtc: vox::rtc::Settings,
    /// Logs conversation interruption evidence
    /// (`VOX_LIVE_GRPC_TRACE_EVIDENCE=1`).
    pub trace_interruptions: bool,
}

/// A Python analyzer: the interpreter and the bridge script it runs.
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
    /// WAV file of the default reference voice
    /// (`VOX_CHATTERBOX_REFERENCE_WAV`).
    pub reference_wav: Option<PathBuf>,
}

impl Server {
    /// Resolves the `serve` flags and the server's environment variables.
    ///
    /// A missing `$VOX_HOME` is created when voice storage uses it. Fails for
    /// invalid flags or values, for analyzer settings given by halves, and
    /// for a non-loopback listen address or voice directory without an API
    /// key.
    pub fn read(args: ServeArgs, environment: &Environment) -> Result<Self, Box<dyn Error>> {
        let listed_preload = environment.text("VOX_PRELOAD")?.unwrap_or_default();
        let flags = args.resolve(&listed_preload)?;
        let upload_limit = match environment.text("VOX_MAX_UPLOAD_BYTES")? {
            Some(value) => value.parse()?,
            None => vox::http::DEFAULT_UPLOAD_BYTES,
        };
        let api_key = environment
            .text("VOX_API_KEY")?
            .map(|key| key.trim().to_owned())
            .filter(|key| !key.is_empty());
        let annotation = annotation(environment)?;
        if !flags.http.ip().is_loopback() && api_key.is_none() {
            return Err("VOX_API_KEY is required for a non-loopback listen address".into());
        }
        let voice_directory = voice_directory(environment, api_key.is_some())?;
        let speech_context = speech_context(environment)?;
        let chatterbox = chatterbox(environment, &flags, voice_directory.is_some())?;
        Ok(Self {
            upload_limit,
            api_key,
            cors_origins: environment.unicode("VOX_CORS_ORIGINS").unwrap_or_default(),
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

fn speech_context(environment: &Environment) -> Result<Option<Bridge>, Box<dyn Error>> {
    let Some(python) = environment.os("VOX_SPEECH_CONTEXT_PYTHON") else {
        return Ok(None);
    };
    let script = environment
        .os("VOX_SPEECH_CONTEXT_BRIDGE")
        .ok_or("VOX_SPEECH_CONTEXT_BRIDGE is required when speech context is configured")?;
    Ok(Some(Bridge {
        python: python.into(),
        script: script.into(),
    }))
}

/// Saved-voice directory, as in Python Vox: `VOX_VOICE_DIRECTORY`, otherwise
/// `$VOX_HOME/voices` (default `~/.vox/voices`). Voice storage needs an API
/// key, so without one the default directory is not used and an explicit
/// `VOX_VOICE_DIRECTORY` is an error. A missing `$VOX_HOME` is created.
fn voice_directory(
    environment: &Environment,
    has_key: bool,
) -> Result<Option<PathBuf>, Box<dyn Error>> {
    if let Some(directory) = environment.os("VOX_VOICE_DIRECTORY") {
        if !has_key {
            return Err("VOX_API_KEY is required for voice storage".into());
        }
        return Ok(Some(directory.into()));
    }
    if !has_key {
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
    let reference_wav = environment
        .os("VOX_CHATTERBOX_REFERENCE_WAV")
        .map(PathBuf::from);
    if reference_wav.is_none() && !voice_storage {
        return Ok(None);
    }
    let mut config = ChatterboxConfig::new(
        PathBuf::from(CHATTERBOX_WORKER),
        flags.models.join("chatterbox"),
        0,
    );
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
mod tests {
    use clap::Parser;

    use super::*;
    use crate::config::{Cli, Command};

    fn read(args: &[&str], variables: &[(&str, &str)]) -> Result<Server, String> {
        let cli = Cli::try_parse_from(["vox", "serve"].iter().chain(args)).unwrap();
        let Command::Serve(args) = cli.command else {
            unreachable!()
        };
        Server::read(args, &Environment::from_pairs(variables.iter().copied()))
            .map_err(|error| error.to_string())
    }

    #[test]
    fn defaults_serve_locally_without_keys_storage_or_analyzers() {
        let server = read(&[], &[]).unwrap();
        assert_eq!(server.upload_limit, vox::http::DEFAULT_UPLOAD_BYTES);
        assert!(server.api_key.is_none() && server.voice_directory.is_none());
        assert!(server.chatterbox.is_none() && server.annotation.is_none());
        assert!(server.speech_context.is_none() && !server.trace_interruptions);
        assert_eq!(server.cors_origins, "");
    }

    #[test]
    fn exposed_listeners_and_voice_directories_require_an_api_key() {
        assert_eq!(
            read(&["--host", "0.0.0.0"], &[("VOX_API_KEY", "  ")])
                .err()
                .unwrap(),
            "VOX_API_KEY is required for a non-loopback listen address"
        );
        assert_eq!(
            read(&[], &[("VOX_VOICE_DIRECTORY", "/voices")])
                .err()
                .unwrap(),
            "VOX_API_KEY is required for voice storage"
        );
        let server = read(
            &["--host", "0.0.0.0"],
            &[("VOX_API_KEY", " key "), ("VOX_VOICE_DIRECTORY", "/voices")],
        )
        .unwrap();
        assert_eq!(server.api_key.as_deref(), Some("key"));
        assert_eq!(server.voice_directory, Some(PathBuf::from("/voices")));
        assert!(server.chatterbox.is_some());
    }

    #[test]
    fn keyed_servers_store_voices_under_a_created_vox_home() {
        let home = tempfile::tempdir().unwrap();
        let vox_home = home.path().join("vox");
        let server = read(
            &[],
            &[
                ("VOX_API_KEY", "key"),
                ("VOX_HOME", vox_home.to_str().unwrap()),
            ],
        )
        .unwrap();
        assert!(vox_home.is_dir());
        assert_eq!(server.voice_directory, Some(vox_home.join("voices")));
    }

    #[test]
    fn analyzer_bridges_and_chatterbox_settings_are_validated() {
        assert_eq!(
            read(&[], &[("VOX_ANNOTATION_PYTHON", "python")])
                .err()
                .unwrap(),
            "VOX_ANNOTATION_PYTHON and VOX_ANNOTATION_BRIDGE must be configured together"
        );
        assert_eq!(
            read(&[], &[("VOX_SPEECH_CONTEXT_PYTHON", "python")])
                .err()
                .unwrap(),
            "VOX_SPEECH_CONTEXT_BRIDGE is required when speech context is configured"
        );
        assert!(read(&[], &[("VOX_CHATTERBOX_MIN_FREE_VRAM_MIB", "lots")]).is_ok());
        let error = read(
            &[],
            &[
                ("VOX_CHATTERBOX_REFERENCE_WAV", "/voice.wav"),
                ("VOX_CHATTERBOX_MIN_FREE_VRAM_MIB", "lots"),
            ],
        )
        .err()
        .unwrap();
        assert!(error.contains("Chatterbox memory settings must be integers"));
        let server = read(
            &["--ttl", "0"],
            &[
                ("VOX_CHATTERBOX_REFERENCE_WAV", "/voice.wav"),
                ("VOX_CHATTERBOX_MIN_FREE_RAM_MIB", "512"),
            ],
        )
        .unwrap();
        let chatterbox = server.chatterbox.unwrap();
        assert_eq!(chatterbox.config.minimum_free_ram_mib, 512);
        assert_eq!(chatterbox.config.idle_timeout, None);
        assert_eq!(chatterbox.reference_wav, Some(PathBuf::from("/voice.wav")));
    }

    #[test]
    fn upload_limits_and_preloads_come_from_the_environment() {
        let server = read(
            &["--preload", "kokoro"],
            &[
                ("VOX_MAX_UPLOAD_BYTES", "1024"),
                ("VOX_PRELOAD", "parakeet,kokoro"),
            ],
        )
        .unwrap();
        assert_eq!(server.upload_limit, 1024);
        assert_eq!(server.flags.preload, ["kokoro", "parakeet"]);
        assert!(read(&[], &[("VOX_MAX_UPLOAD_BYTES", "big")]).is_err());
    }
}
