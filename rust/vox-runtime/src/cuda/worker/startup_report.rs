//! The GPU memory diagnosis attached to a CUDA worker's failed start-up.

use std::io;

use crate::cuda::headroom::DeviceMemory;

/// Describes CUDA `device`'s free and total memory, or why `memory` could not
/// be measured. The figure is marked as taken before the worker was reaped
/// when `reaped` is false.
pub(super) fn describe(device: u32, memory: io::Result<DeviceMemory>, reaped: bool) -> String {
    let report = match memory {
        Ok(memory) => format!(
            "GPU {device} had {} MiB free of {} MiB",
            memory.free_mib(),
            memory.total_mib()
        ),
        Err(error) => format!("free memory on GPU {device} could not be measured: {error}"),
    };
    if reaped {
        report
    } else {
        format!("{report} (worker not yet reaped)")
    }
}
