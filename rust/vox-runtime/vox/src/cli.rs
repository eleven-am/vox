//! Command line of the `vox` binary, mirroring Python Vox's `vox serve`
//! flags and their environment variables.

use std::{
    env,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::PathBuf,
    time::Duration,
};

use clap::{Parser, Subcommand, ValueEnum};

/// Directory the image bundles Parakeet, Kokoro, Chatterbox and Smart Turn in.
pub const BUNDLED_MODELS: &str = "/opt/vox/models";

#[derive(Parser)]
#[command(name = "vox", version, about = "Vox speech runtime")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
    /// Start the Vox HTTP and gRPC server with the bundled models.
    Serve(ServeArgs),
    /// Load Parakeet and Kokoro from explicit paths, report readiness and exit.
    CheckModels {
        parakeet: PathBuf,
        warmup_wav: PathBuf,
        silero: PathBuf,
        kokoro: PathBuf,
    },
    /// Import saved voices from a Python Vox voices directory.
    ImportPythonVoices {
        source: PathBuf,
        destination: PathBuf,
        /// Confirms every imported speaker consented to voice cloning.
        #[arg(long, required = true)]
        consent_attested: bool,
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
    /// Address to bind to. A non-loopback address requires VOX_API_KEY.
    #[arg(long = "host", default_value_t = IpAddr::V4(Ipv4Addr::LOCALHOST))]
    bind_host: IpAddr,
    /// Device to run on. This build runs on CUDA only.
    #[arg(long, value_enum, default_value_t = Device::Auto, env = "VOX_DEVICE")]
    device: Device,
    /// Accepted for Python compatibility; the three bundled models stay resident.
    #[arg(long = "max-loaded", default_value_t = 3)]
    _max_loaded: u32,
    /// Seconds an idle Chatterbox worker stays loaded (0 keeps it warm).
    #[arg(long, default_value_t = 300, env = "VOX_CHATTERBOX_IDLE_SECONDS")]
    ttl: u64,
    /// Accepted for Python compatibility; the runtime keeps no trimmable model memory.
    #[arg(long = "idle-trim-ttl", default_value_t = 0, env = "VOX_IDLE_TRIM_TTL")]
    _idle_trim_ttl: u64,
    /// Model to warm at startup (repeatable). Env: VOX_PRELOAD=ref1,ref2.
    #[arg(long = "preload")]
    preload_models: Vec<String>,
    /// Accepted for Python compatibility; Silero VAD is always loaded.
    #[arg(long = "preload-vad", env = "VOX_PRELOAD_VAD")]
    _preload_vad: bool,
    /// Turn detector to warm at startup; Smart Turn, which serves the LiveKit
    /// names, is always loaded.
    #[arg(long, env = "VOX_PRELOAD_TURN_DETECTOR")]
    preload_turn_detector: Option<String>,
    /// Directory holding the bundled models.
    #[arg(long, env = "VOX_MODELS", default_value = BUNDLED_MODELS)]
    pub models: PathBuf,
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
    pub http: SocketAddr,
    /// gRPC listen address, or `None` when gRPC is disabled.
    pub grpc: Option<SocketAddr>,
    /// Chatterbox idle unload delay; `None` keeps it warm.
    pub chatterbox_idle: Option<Duration>,
    /// Bundled models to warm at startup, flags first, then VOX_PRELOAD.
    pub preload: Vec<String>,
    pub models: PathBuf,
}

impl ServeArgs {
    /// Checks the flags and resolves them into server settings.
    pub fn resolve(self) -> Result<Serve, String> {
        if matches!(self.device, Device::Cpu | Device::Mps) {
            return Err("This Vox build runs on CUDA only; use --device auto or cuda".into());
        }
        if let Some(detector) = &self.preload_turn_detector {
            if !vox::is_turn_detector(detector) {
                return Err(format!("Unknown turn detector to preload: {detector}"));
            }
        }
        let mut preload = Vec::new();
        let listed = env::var("VOX_PRELOAD").unwrap_or_default();
        let from_env = listed.split(',').map(str::trim).map(str::to_owned);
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
            models: self.models,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn serve(args: &[&str]) -> Result<Serve, String> {
        let cli =
            Cli::try_parse_from(["vox", "serve"].iter().chain(args)).map_err(|e| e.to_string())?;
        let Command::Serve(args) = cli.command else {
            unreachable!()
        };
        args.resolve()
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

    #[test]
    fn cpu_devices_and_unknown_detectors_are_rejected() {
        assert!(serve(&["--device", "cpu"]).is_err());
        assert!(serve(&["--preload-turn-detector", "ten"]).is_err());
        assert!(serve(&["--device", "unknown"]).is_err());
    }
}
