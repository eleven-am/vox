//! Native CUDA engine processes and the contracts they share with Vox.
//!
//! A CUDA engine runs in its own worker process. [`Worker`] owns that process
//! and its line-delimited [`Reply`] protocol; the submodules own model assets,
//! execution-provider placement, device headroom, residency reporting and the
//! reference-voice wire format.

use std::{io, process::Stdio};

pub mod headroom;
pub mod model_assets;
mod placement;
mod protocol;
pub mod recovery;
pub mod reference;
mod residency;
mod stderr;
mod worker;

pub use model_assets::checked_asset;
pub use placement::{provider, verify_placement};
pub use protocol::{write_reply, Reply};
pub use residency::{status_kib, ResidentWorker, WorkerPresence};
pub use worker::Worker;

/// The stderr line a worker prints once its CUDA provider has registered.
pub const STARTUP_MARKER: &str = "vox: cuda startup complete";
/// Longest audio, in seconds, one synthesis request may render.
pub const MAX_SYNTHESIS_SECONDS: u32 = 30;

/// Fails unless `nvidia-smi` reports a usable NVIDIA driver and GPU.
pub fn require_gpu() -> io::Result<()> {
    let output = std::process::Command::new("nvidia-smi")
        .arg("-L")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|error| io::Error::other(format!("an NVIDIA GPU is required: {error}")))?;
    if !output.success() {
        return Err(io::Error::other(
            "an NVIDIA GPU is required: no usable NVIDIA driver",
        ));
    }
    Ok(())
}
