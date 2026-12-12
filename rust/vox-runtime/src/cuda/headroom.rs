use std::{io, process::Stdio, time::Duration};

use tokio::{process::Command, time::timeout};

#[cfg(target_os = "linux")]
const MIB: u64 = 1024 * 1024;
const PROBE_TIMEOUT: Duration = Duration::from_secs(2);

pub async fn available_vram_mib(device: u32) -> io::Result<u64> {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let selector = if let Some(visible) = &visible {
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
        ""
    } else {
        return Err(io::Error::other(
            "CUDA memory probe needs an explicit visible device",
        ));
    };
    let mut probe = Command::new("nvidia-smi");
    if selector.starts_with("GPU-") {
        probe.args(["-i", selector]);
    }
    let output = timeout(
        PROBE_TIMEOUT,
        probe
            .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .output(),
    )
    .await
    .map_err(io::Error::other)??;
    if !output.status.success() {
        return Err(io::Error::other("could not measure free CUDA memory"));
    }
    if !selector.is_empty() && !selector.starts_with("GPU-") && selector != "0" {
        return Err(io::Error::other(
            "CUDA memory probe requires a GPU UUID on a multi-device host",
        ));
    }
    parse_free_mib(&output.stdout)
}

fn parse_free_mib(output: &[u8]) -> io::Result<u64> {
    std::str::from_utf8(output)
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .ok_or_else(|| io::Error::other("invalid CUDA memory measurement"))
}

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
}
