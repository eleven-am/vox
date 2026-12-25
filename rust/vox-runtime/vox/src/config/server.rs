//! Settings of `vox serve`: its flags joined with the server's environment
//! variables, all checked before any listener binds or model starts.

use std::{error::Error, path::PathBuf, str::FromStr};

use isis_sdk::IpPrefix;
use vox::access::{Access, Admission, Settings, DEFAULT_ISSUER};
use vox_tts::ChatterboxConfig;

use super::{cli::Serve, cli::ServeArgs, rtc, Environment};

/// Everything `vox serve` runs with.
pub struct Server {
    /// Listen addresses, bundle and preloads from the flags.
    pub flags: Serve,
    /// Largest accepted upload in bytes (`VOX_MAX_UPLOAD_BYTES`).
    pub upload_limit: usize,
    /// Who may call: ISIS when `VOX_ISIS_AUDIENCE` is set, otherwise nobody
    /// is checked and the listeners are loopback only.
    pub access: Access,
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
    /// invalid flags or values (including the upload limit, CORS origins,
    /// ISIS settings and TURN credentials, which their owners check), for
    /// annotation settings given by halves, and for a non-loopback listen
    /// address or voice directory without ISIS.
    pub fn read(args: ServeArgs, environment: &Environment) -> Result<Self, Box<dyn Error>> {
        let listed_preload = environment.text("VOX_PRELOAD")?.unwrap_or_default();
        let flags = args.resolve(&listed_preload)?;
        let upload_limit = match environment.text("VOX_MAX_UPLOAD_BYTES")? {
            Some(value) => vox::http::parse_upload_limit(&value)?,
            None => vox::http::DEFAULT_UPLOAD_BYTES,
        };
        environment.reject_retired(&["VOX_API_KEY"], api_key_replacement(environment))?;
        let cors_origins = environment.unicode("VOX_CORS_ORIGINS").unwrap_or_default();
        vox::http::check_cors_origins(&cors_origins)?;
        let access = access(environment, &cors_origins, flags.http.ip().is_loopback())?;
        let annotation = annotation(environment)?;
        let voice_directory = voice_directory(environment, &access)?;
        let speech_context = flags.bundle.speech_context_if_present()?;
        let chatterbox = chatterbox(environment, &flags, voice_directory.is_some())?;
        Ok(Self {
            upload_limit,
            access,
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

/// ISIS access from `VOX_ISIS_AUDIENCE`, the public origin Vox is registered
/// under, with `VOX_ISIS_ISSUER` (default [`DEFAULT_ISSUER`]), the
/// comma-separated `VOX_ISIS_TRUSTED_PROXIES` networks, and the browser
/// origins of `cors_origins` as the origins a signed-in session may send.
/// Without an audience no identity is required, and the other two settings
/// are an error. A listener that is not on loopback must name its trusted
/// proxies.
fn access(
    environment: &Environment,
    cors_origins: &str,
    loopback: bool,
) -> Result<Access, Box<dyn Error>> {
    let audience = nonblank(environment, "VOX_ISIS_AUDIENCE")?;
    let issuer = nonblank(environment, "VOX_ISIS_ISSUER")?;
    let proxies = nonblank(environment, "VOX_ISIS_TRUSTED_PROXIES")?;
    let Some(audience) = audience else {
        if issuer.is_some() || proxies.is_some() {
            return Err(
                "VOX_ISIS_ISSUER and VOX_ISIS_TRUSTED_PROXIES need VOX_ISIS_AUDIENCE".into(),
            );
        }
        if !loopback {
            return Err("VOX_ISIS_AUDIENCE is required for a non-loopback listen address".into());
        }
        return Ok(Access::open());
    };
    let trusted_proxies = match proxies {
        Some(list) => trusted_proxies(&list)?,
        None if loopback => Vec::new(),
        None => {
            return Err(
                "VOX_ISIS_TRUSTED_PROXIES is required for a non-loopback listen address".into(),
            )
        }
    };
    let settings = Settings {
        issuer: issuer.unwrap_or_else(|| DEFAULT_ISSUER.into()),
        admission: Admission {
            audience,
            trusted_proxies,
            session_origins: cors_origins
                .split(',')
                .map(str::trim)
                .filter(|origin| !origin.is_empty())
                .map(str::to_owned)
                .collect(),
        },
    };
    Ok(Access::connect(&settings)?)
}

/// What an operator who still sets `VOX_API_KEY` should do instead.
fn api_key_replacement(environment: &Environment) -> &'static str {
    match nonblank(environment, "VOX_ISIS_AUDIENCE") {
        Ok(Some(_)) => "remove it, since VOX_ISIS_AUDIENCE already requires ISIS identities",
        _ => "set VOX_ISIS_AUDIENCE to require ISIS identities",
    }
}

/// The networks of a comma-separated list, ignoring blank entries. Fails for
/// an entry that is not a network and for a list naming none.
fn trusted_proxies(list: &str) -> Result<Vec<IpPrefix>, Box<dyn Error>> {
    let networks = list
        .split(',')
        .map(str::trim)
        .filter(|network| !network.is_empty())
        .map(IpPrefix::from_str)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("Invalid VOX_ISIS_TRUSTED_PROXIES: {error}"))?;
    if networks.is_empty() {
        return Err("Invalid VOX_ISIS_TRUSTED_PROXIES: no network is named".into());
    }
    Ok(networks)
}

fn nonblank(environment: &Environment, name: &str) -> Result<Option<String>, Box<dyn Error>> {
    Ok(environment
        .text(name)?
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty()))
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

/// Saved-voice directory, as in Python Vox: `VOX_VOICE_DIRECTORY`, otherwise
/// `$VOX_HOME/voices` (default `~/.vox/voices`). Voice storage needs ISIS,
/// so without it the default directory is not used and an explicit
/// `VOX_VOICE_DIRECTORY` is an error. A missing `$VOX_HOME` is created.
fn voice_directory(
    environment: &Environment,
    access: &Access,
) -> Result<Option<PathBuf>, Box<dyn Error>> {
    if let Some(directory) = environment.os("VOX_VOICE_DIRECTORY") {
        access.check_voice_storage(true)?;
        return Ok(Some(directory.into()));
    }
    if !access.may_store_voices() {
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
    let bundle = &flags.bundle;
    let reference_wav = environment
        .os("VOX_CHATTERBOX_REFERENCE_WAV")
        .map(PathBuf::from)
        .or_else(|| bundle.default_voice_if_present());
    if reference_wav.is_none() && !voice_storage {
        return Ok(None);
    }
    let mut config = ChatterboxConfig::new(
        bundle.chatterbox_worker().to_owned(),
        bundle.chatterbox().to_owned(),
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
mod tests;
