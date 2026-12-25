//! Command line of the `vox` binary, mirroring Python Vox's `vox serve`
//! flags and the environment variables clap reads for them.

use std::{
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::PathBuf,
    time::Duration,
};

use super::bundle::{Bundle, BUNDLED_MODELS};
use clap::{builder::BoolishValueParser, Parser, Subcommand, ValueEnum};

/// The parsed `vox` command line.
#[derive(Parser)]
#[command(name = "vox", version, about = "Vox speech runtime")]
pub struct Cli {
    /// The subcommand to run.
    #[command(subcommand)]
    pub command: Command,
}

/// What the `vox` binary does.
#[derive(Subcommand)]
pub enum Command {
    /// Start the Vox HTTP and gRPC server with the bundled models.
    Serve(ServeArgs),
    /// Verify the image bundle is complete, without a GPU, and exit.
    CheckBundle(BundleArgs),
    /// Load Parakeet and Kokoro from explicit paths, report readiness and exit.
    CheckModels {
        /// Parakeet model directory.
        parakeet: PathBuf,
        /// WAV file Parakeet transcribes to warm up.
        warmup_wav: PathBuf,
        /// Silero VAD model file.
        silero: PathBuf,
        /// Kokoro model directory.
        kokoro: PathBuf,
    },
    /// Import saved voices from a Python Vox voices directory.
    ImportPythonVoices {
        /// Python Vox voices directory to read.
        source: PathBuf,
        /// Voice directory to import into.
        destination: PathBuf,
    },
}

/// Python Vox's `vox serve` flags.
#[derive(clap::Args)]
pub struct ServeArgs {
    /// HTTP port to listen on.
    #[arg(long, default_value_t = 11435)]
    port: u16,
    /// gRPC port to listen on (0 to disable).
    #[arg(long, default_value_t = 9090)]
    grpc_port: u16,
    /// Address to bind to. A non-loopback address requires VOX_ISIS_AUDIENCE.
    #[arg(long = "host", default_value_t = IpAddr::V4(Ipv4Addr::LOCALHOST))]
    bind_host: IpAddr,
    /// Device to run on. This build runs on CUDA only.
    #[arg(long, value_enum, default_value_t = Device::Auto, env = "VOX_DEVICE")]
    device: Device,
    /// Accepted for Python compatibility; the three bundled models stay resident.
    #[arg(long = "max-loaded", default_value_t = 3)]
    _max_loaded: u32,
    /// Seconds an idle Chatterbox worker stays loaded (0 keeps it warm).
    /// Any positive value is accepted, as in Python Vox.
    #[arg(long, default_value_t = 300, env = "VOX_CHATTERBOX_IDLE_SECONDS")]
    ttl: u64,
    /// Accepted for Python compatibility; the runtime keeps no trimmable model memory.
    #[arg(long = "idle-trim-ttl", default_value_t = 0, env = "VOX_IDLE_TRIM_TTL")]
    _idle_trim_ttl: u64,
    /// Model to warm at startup (repeatable). Env: VOX_PRELOAD=ref1,ref2.
    /// An unknown model is logged and skipped, as in Python Vox.
    #[arg(long = "preload")]
    preload_models: Vec<String>,
    /// Accepted for Python compatibility; Silero VAD is always loaded. The
    /// environment value is read as Python's Click reads a boolean flag:
    /// 1/true/t/yes/y/on or 0/false/f/no/n/off, in any case.
    #[arg(long = "preload-vad", env = "VOX_PRELOAD_VAD", value_parser = BoolishValueParser::new())]
    _preload_vad: bool,
    /// Turn detector to warm at startup; Smart Turn, which serves the LiveKit
    /// names, is always loaded. An unknown name is logged and ignored, as in
    /// Python Vox.
    #[arg(long, env = "VOX_PRELOAD_TURN_DETECTOR")]
    preload_turn_detector: Option<String>,
    #[command(flatten)]
    bundle: BundleArgs,
}

/// The flag locating the bundled models, shared by `serve` and
/// `check-bundle`.
#[derive(clap::Args)]
pub struct BundleArgs {
    /// Directory holding the bundled models.
    #[arg(long, env = "VOX_MODELS", default_value = BUNDLED_MODELS)]
    models: PathBuf,
}

impl BundleArgs {
    /// The bundle under the models directory.
    pub fn bundle(&self) -> Bundle {
        Bundle::in_directory(&self.models)
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Device {
    Auto,
    Cuda,
    Cpu,
    Mps,
}

/// Validated `serve` settings.
pub struct Serve {
    /// HTTP listen address.
    pub http: SocketAddr,
    /// gRPC listen address, or `None` when gRPC is disabled.
    pub grpc: Option<SocketAddr>,
    /// Chatterbox idle unload delay; `None` keeps it warm.
    pub chatterbox_idle: Option<Duration>,
    /// Bundled models to warm at startup, flags first, then VOX_PRELOAD.
    pub preload: Vec<String>,
    /// The model and worker paths of the bundle.
    pub bundle: Bundle,
}

impl ServeArgs {
    /// Checks the flags and resolves them into server settings.
    ///
    /// `listed_preload` is the comma-separated `VOX_PRELOAD` value; its models
    /// follow the `--preload` flags, without duplicates or blank names. An
    /// unknown turn detector is logged as a warning and ignored. Fails for a
    /// device other than CUDA.
    pub fn resolve(self, listed_preload: &str) -> Result<Serve, String> {
        if matches!(self.device, Device::Cpu | Device::Mps) {
            return Err("This Vox build runs on CUDA only; use --device auto or cuda".into());
        }
        if let Some(detector) = &self.preload_turn_detector {
            if !vox::is_turn_detector(detector) {
                tracing::warn!("Failed to preload turn detector {detector}: unknown turn detector");
            }
        }
        let mut preload = Vec::new();
        let from_env = listed_preload.split(',').map(str::trim).map(str::to_owned);
        for name in self.preload_models.into_iter().chain(from_env) {
            if !name.is_empty() && !preload.contains(&name) {
                preload.push(name);
            }
        }
        Ok(Serve {
            http: SocketAddr::new(self.bind_host, self.port),
            grpc: (self.grpc_port != 0).then(|| SocketAddr::new(self.bind_host, self.grpc_port)),
            chatterbox_idle: (self.ttl > 0).then(|| Duration::from_secs(self.ttl)),
            preload,
            bundle: self.bundle.bundle(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn serve_with_env(args: &[&str], listed_preload: &str) -> Result<Serve, String> {
        let cli =
            Cli::try_parse_from(["vox", "serve"].iter().chain(args)).map_err(|e| e.to_string())?;
        let Command::Serve(args) = cli.command else {
            unreachable!()
        };
        args.resolve(listed_preload)
    }

    fn serve(args: &[&str]) -> Result<Serve, String> {
        serve_with_env(args, "")
    }

    #[test]
    fn python_serve_flags_resolve_to_listen_addresses_and_idle_policy() {
        let defaults = serve(&[]).unwrap();
        assert_eq!(
            defaults.http,
            "127.0.0.1:11435".parse::<SocketAddr>().unwrap()
        );
        assert_eq!(
            defaults.grpc,
            Some("127.0.0.1:9090".parse::<SocketAddr>().unwrap())
        );
        assert_eq!(defaults.chatterbox_idle, Some(Duration::from_secs(300)));
        let custom = serve(&[
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--grpc-port",
            "0",
            "--ttl",
            "0",
            "--max-loaded",
            "2",
            "--preload",
            "chatterbox",
            "--preload-turn-detector",
            "livekit",
        ])
        .unwrap();
        assert_eq!(custom.http, "0.0.0.0:8000".parse::<SocketAddr>().unwrap());
        assert_eq!(custom.grpc, None);
        assert_eq!(custom.chatterbox_idle, None);
        assert_eq!(custom.preload, ["chatterbox"]);
    }

    fn bundle_args(args: &[&str]) -> BundleArgs {
        let cli = Cli::try_parse_from(["vox", "check-bundle"].iter().chain(args)).unwrap();
        let Command::CheckBundle(args) = cli.command else {
            unreachable!()
        };
        args
    }

    #[test]
    fn check_bundle_defaults_to_the_bundled_models_and_takes_a_models_flag() {
        assert_eq!(bundle_args(&[]).models, PathBuf::from(BUNDLED_MODELS));
        assert_eq!(
            bundle_args(&["--models", "/custom"]).models,
            PathBuf::from("/custom")
        );
    }

    #[test]
    fn cpu_devices_are_rejected_and_unknown_detectors_ignored() {
        assert!(serve(&["--device", "cpu"]).is_err());
        assert!(serve(&["--device", "unknown"]).is_err());
        assert!(serve(&["--preload-turn-detector", "ten"]).is_ok());
    }

    #[test]
    fn idle_limits_beyond_an_hour_are_kept() {
        let settings = serve(&["--ttl", "7200"]).unwrap();
        assert_eq!(settings.chatterbox_idle, Some(Duration::from_secs(7200)));
    }

    #[test]
    fn preload_lists_flags_then_the_environment_without_blanks_or_duplicates() {
        let settings = serve_with_env(
            &["--preload", "kokoro", "--preload", "chatterbox"],
            " chatterbox, ,parakeet,kokoro,",
        )
        .unwrap();
        assert_eq!(settings.preload, ["kokoro", "chatterbox", "parakeet"]);
    }
}
