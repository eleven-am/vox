//! The memory report: device headroom, this process, and each resident
//! model.

use serde::Serialize;
use vox_runtime::cuda::{headroom, status_kib};

use super::resident::ModelMemory;
use crate::Vox;

/// Device, process and per-model memory, as Python Vox's memory report.
#[derive(Serialize)]
pub(crate) struct MemoryStatus {
    device: DeviceMemory,
    process: ProcessMemory,
    idle_trim_seconds: u64,
    estimated_loaded_vram_bytes: Option<u64>,
    active_model_count: usize,
    models: Vec<ModelMemory>,
}

#[derive(Serialize)]
struct DeviceMemory {
    device: &'static str,
    free_bytes: Option<u64>,
    total_bytes: Option<u64>,
    torch_allocated_bytes: Option<u64>,
    torch_reserved_bytes: Option<u64>,
}

#[derive(Serialize)]
struct ProcessMemory {
    rss_bytes: Option<u64>,
    peak_rss_bytes: Option<u64>,
    cgroup_current_bytes: Option<u64>,
    cgroup_peak_bytes: Option<u64>,
    cgroup_limit_bytes: Option<u64>,
}

impl ProcessMemory {
    fn snapshot() -> Self {
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let read = |file: &str| std::fs::read_to_string(file).ok()?.trim().parse().ok();
        Self {
            rss_bytes: status_kib(&status, "VmRSS:"),
            peak_rss_bytes: status_kib(&status, "VmHWM:"),
            cgroup_current_bytes: read("/sys/fs/cgroup/memory.current"),
            cgroup_peak_bytes: read("/sys/fs/cgroup/memory.peak"),
            cgroup_limit_bytes: read("/sys/fs/cgroup/memory.max"),
        }
    }
}

impl Vox {
    /// The current memory report. The device is probed by one request at a
    /// time; a concurrent request reports its memory as unknown.
    pub(crate) async fn memory_status(&self) -> MemoryStatus {
        let device = match self.memory_probe.try_lock() {
            Ok(_probe) => headroom::device_memory(self.cuda_device).await.ok(),
            Err(_) => None,
        };
        let models: Vec<_> = self.resident_models(true).collect();
        let active_model_count = models
            .iter()
            .filter(|memory| memory.model.ref_count > 0)
            .count();
        MemoryStatus {
            device: DeviceMemory {
                device: "cuda",
                free_bytes: device.as_ref().map(|device| device.free_bytes),
                total_bytes: device.map(|device| device.total_bytes),
                torch_allocated_bytes: None,
                torch_reserved_bytes: None,
            },
            process: ProcessMemory::snapshot(),
            idle_trim_seconds: 0,
            estimated_loaded_vram_bytes: None,
            active_model_count,
            models,
        }
    }
}
