//! GPU and host memory headroom, measured before loading a model.

use std::{io, process::Stdio, time::Duration};

use tokio::{process::Command, time::timeout};

const MIB: u64 = 1024 * 1024;
const PROBE_TIMEOUT: Duration = Duration::from_secs(2);

/// Free memory, in MiB, on CUDA `device` as `nvidia-smi` reports it.
pub async fn available_vram_mib(device: u32) -> io::Result<u64> {
    let output = query_gpu(device, "--query-gpu=memory.free").await?;
    parse_free_mib(&output)
}

/// A CUDA device's memory.
pub struct DeviceMemory {
    /// Free memory in bytes.
    pub free_bytes: u64,
    /// Total memory in bytes.
    pub total_bytes: u64,
}

impl DeviceMemory {
    /// Free memory in MiB.
    pub fn free_mib(&self) -> u64 {
        self.free_bytes / MIB
    }

    /// Total memory in MiB.
    pub fn total_mib(&self) -> u64 {
        self.total_bytes / MIB
    }
}

/// Free and total memory on CUDA `device` as `nvidia-smi` reports it.
pub async fn device_memory(device: u32) -> io::Result<DeviceMemory> {
    let output = query_gpu(device, "--query-gpu=memory.free,memory.total").await?;
    parse_device_memory(&output)
}

async fn query_gpu(device: u32, fields: &str) -> io::Result<Vec<u8>> {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let selector = gpu_selector(device, visible.as_deref())?;
    let mut probe = Command::new("nvidia-smi");
    probe.args(["-i", selector]);
    let output = timeout(
        PROBE_TIMEOUT,
        probe
            .args([fields, "--format=csv,noheader,nounits"])
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .output(),
    )
    .await
    .map_err(io::Error::other)??;
    if !output.status.success() {
        return Err(io::Error::other("could not measure free CUDA memory"));
    }
    Ok(output.stdout)
}

fn gpu_selector(device: u32, visible: Option<&str>) -> io::Result<&str> {
    let selector = if let Some(visible) = visible {
        visible
            .split(',')
            .nth(device as usize)
            .filter(|id| {
                id.bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
                    && !id.is_empty()
                    && !id.starts_with('-')
            })
            .ok_or_else(|| io::Error::other("cannot resolve the visible CUDA device"))?
    } else if device == 0 {
        "0"
    } else {
        return Err(io::Error::other(
            "CUDA memory probe needs an explicit visible device",
        ));
    };
    if !selector.starts_with("GPU-") && selector != "0" {
        return Err(io::Error::other(
            "CUDA memory probe requires a GPU UUID on a multi-device host",
        ));
    }
    Ok(selector)
}

fn parse_free_mib(output: &[u8]) -> io::Result<u64> {
    std::str::from_utf8(output)
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .ok_or_else(|| io::Error::other("invalid CUDA memory measurement"))
}

fn parse_device_memory(output: &[u8]) -> io::Result<DeviceMemory> {
    let (free, total) = std::str::from_utf8(output)
        .ok()
        .and_then(|value| value.trim().split_once(','))
        .ok_or_else(|| io::Error::other("invalid CUDA memory measurement"))?;
    let bytes = |value: &str| {
        parse_free_mib(value.as_bytes())
            .ok()
            .and_then(|mib| mib.checked_mul(MIB))
            .ok_or_else(|| io::Error::other("invalid CUDA memory measurement"))
    };
    let free_bytes = bytes(free)?;
    let total_bytes = bytes(total)?;
    if free_bytes > total_bytes || total_bytes == 0 {
        return Err(io::Error::other("inconsistent CUDA memory measurement"));
    }
    Ok(DeviceMemory {
        free_bytes,
        total_bytes,
    })
}

/// Memory available to this process, in MiB: the host's available memory,
/// capped by the headroom left in its cgroup's limit.
#[cfg(target_os = "linux")]
pub fn available_ram_mib() -> io::Result<u64> {
    let limit = std::fs::read_to_string("/sys/fs/cgroup/memory.max")?;
    let meminfo = std::fs::read_to_string("/proc/meminfo")?;
    let host = meminfo
        .lines()
        .find_map(|line| {
            let (_, value) = line.split_once("MemAvailable:")?;
            value.split_whitespace().next()?.parse::<u64>().ok()
        })
        .ok_or_else(|| io::Error::other("host memory headroom is unavailable"))?
        / 1024;
    if limit.trim() == "max" {
        return Ok(host);
    }
    let current = std::fs::read_to_string("/sys/fs/cgroup/memory.current")?;
    let group =
        parse_free_mib(limit.as_bytes())?.saturating_sub(parse_free_mib(current.as_bytes())?) / MIB;
    Ok(group.min(host))
}

/// Memory available to this process; unsupported off Linux.
#[cfg(not(target_os = "linux"))]
pub fn available_ram_mib() -> io::Result<u64> {
    Err(io::Error::other(
        "Linux cgroup memory measurements are required",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_memory_requires_one_numeric_reading() {
        assert_eq!(parse_free_mib(b"6123\n").unwrap(), 6123);
        assert!(parse_free_mib(b"6123\n7423\n").is_err());
        assert!(parse_free_mib(b"Not Supported").is_err());
    }

    #[test]
    fn device_memory_preserves_bytes_and_rejects_multiple_devices() {
        let memory = parse_device_memory(b"6123, 16384\n").unwrap();
        assert_eq!(memory.free_bytes, 6123 * MIB);
        assert_eq!(memory.total_bytes, 16384 * MIB);
        assert!(parse_device_memory(b"6123, 16384\n2048, 4096\n").is_err());
        assert!(parse_device_memory(b"9000, 8000").is_err());
    }

    #[test]
    fn gpu_probe_uses_an_explicit_selector_for_the_default_device() {
        assert_eq!(gpu_selector(0, None).unwrap(), "0");
        assert_eq!(gpu_selector(0, Some("0")).unwrap(), "0");
        assert_eq!(gpu_selector(1, Some("GPU-a,GPU-b")).unwrap(), "GPU-b");
        assert!(gpu_selector(0, Some("1")).is_err());
    }
}
