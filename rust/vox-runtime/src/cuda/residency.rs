//! Residency reporting for CUDA worker processes: which worker is running,
//! since when, and how much memory it holds.

use std::{
    io,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Weak,
    },
    time::{SystemTime, UNIX_EPOCH},
};

/// Where a CUDA worker reports itself while its process runs, so its status
/// can be read without owning the worker. Clones share it.
#[derive(Clone)]
pub struct WorkerPresence(Arc<std::sync::Mutex<Weak<ResidentProcess>>>);

/// The running process attached to a [`WorkerPresence`]; dropping it detaches
/// the process.
pub(super) struct Instance(Arc<ResidentProcess>);

struct ResidentProcess {
    identity: Option<ProcessIdentity>,
    loaded_ms: u64,
    last_used_ms: AtomicU64,
    attached: AtomicBool,
}

/// A running CUDA worker's status.
pub struct ResidentWorker {
    /// When the worker started, in Unix seconds.
    pub loaded_at: f64,
    /// When the worker last received a request, in Unix seconds.
    pub last_used: f64,
    /// The process's resident memory in bytes, when requested and readable.
    pub rss_bytes: Option<u64>,
    /// The process's peak resident memory in bytes, when requested and
    /// readable.
    pub peak_rss_bytes: Option<u64>,
}

impl Default for WorkerPresence {
    fn default() -> Self {
        Self(Arc::new(std::sync::Mutex::new(Weak::new())))
    }
}

impl WorkerPresence {
    pub(super) fn attach(&self, pid: u32) -> Instance {
        let identity = ProcessIdentity::read(pid).ok();
        let now = unix_ms();
        let resident = Arc::new(ResidentProcess {
            identity,
            loaded_ms: now,
            last_used_ms: AtomicU64::new(now),
            attached: AtomicBool::new(true),
        });
        *self.0.lock().unwrap() = Arc::downgrade(&resident);
        Instance(resident)
    }

    /// The attached worker's status, or `None` if no worker is attached or
    /// its process has exited. With `include_rss`, its memory use is read
    /// from `/proc`.
    pub fn snapshot(&self, include_rss: bool) -> Option<ResidentWorker> {
        let resident = self.0.lock().unwrap().upgrade()?;
        let identity = resident.identity.as_ref()?;
        let memory_status = if include_rss {
            if !identity.is_current() {
                return None;
            }
            identity.memory_status()
        } else {
            None
        };
        if !identity.is_current() {
            return None;
        }
        let current = self.0.lock().unwrap();
        if !current.ptr_eq(&Arc::downgrade(&resident)) || !resident.attached.load(Ordering::Acquire)
        {
            return None;
        }
        Some(ResidentWorker {
            loaded_at: resident.loaded_ms as f64 / 1000.0,
            last_used: resident.last_used_ms.load(Ordering::Relaxed) as f64 / 1000.0,
            rss_bytes: memory_status
                .as_deref()
                .and_then(|status| status_kib(status, "VmRSS:")),
            peak_rss_bytes: memory_status
                .as_deref()
                .and_then(|status| status_kib(status, "VmHWM:")),
        })
    }
}

impl Instance {
    pub(super) fn used(&self) {
        self.0.last_used_ms.fetch_max(unix_ms(), Ordering::Relaxed);
    }

    pub(super) fn is_running(&self) -> bool {
        self.0
            .identity
            .as_ref()
            .is_some_and(ProcessIdentity::is_current)
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        self.0.attached.store(false, Ordering::Release);
    }
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[derive(PartialEq, Eq)]
struct ProcessIdentity {
    pid: u32,
    start_ticks: u64,
}

impl ProcessIdentity {
    #[cfg(target_os = "linux")]
    fn read(pid: u32) -> io::Result<Self> {
        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat"))?;
        let start_ticks =
            start_ticks(&stat).ok_or_else(|| io::Error::other("CUDA worker is not running"))?;
        Ok(Self { pid, start_ticks })
    }

    #[cfg(not(target_os = "linux"))]
    fn read(pid: u32) -> io::Result<Self> {
        Ok(Self {
            pid,
            start_ticks: 0,
        })
    }

    fn is_current(&self) -> bool {
        Self::read(self.pid).is_ok_and(|current| current == *self)
    }

    fn memory_status(&self) -> Option<String> {
        std::fs::read_to_string(format!("/proc/{}/status", self.pid)).ok()
    }
}

/// The value of the `name` field of a `/proc/<pid>/status` text, given in kB,
/// converted to bytes.
pub fn status_kib(status: &str, name: &str) -> Option<u64> {
    let value = status.lines().find_map(|line| line.strip_prefix(name))?;
    let mut fields = value.split_whitespace();
    let kib = fields.next()?.parse::<u64>().ok()?;
    (fields.next()? == "kB").then_some(kib.checked_mul(1024)?)
}

#[cfg(any(test, target_os = "linux"))]
fn start_ticks(stat: &str) -> Option<u64> {
    let (_, values) = stat.rsplit_once(") ")?;
    let mut values = values.split_whitespace();
    if matches!(values.next()?, "Z" | "X" | "x") {
        return None;
    }
    values.nth(18)?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residency_tracks_the_current_instance_and_clears_on_drop() {
        let presence = WorkerPresence::default();
        let first = presence.attach(std::process::id());
        let second = presence.attach(std::process::id());
        drop(first);
        let snapshot = presence.snapshot(false).unwrap();
        assert!(snapshot.loaded_at > 0.0 && snapshot.last_used >= snapshot.loaded_at);
        drop(second);
        assert!(presence.snapshot(false).is_none());
    }

    #[test]
    fn proc_status_fields_use_bytes_and_reject_other_units() {
        assert_eq!(
            status_kib("VmHWM:\t127 kB\nVmRSS:\t100 kB\n", "VmRSS:"),
            Some(102_400)
        );
        assert_eq!(status_kib("VmRSS: 100 MB", "VmRSS:"), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn residency_reports_current_and_peak_rss_only_when_requested() {
        let presence = WorkerPresence::default();
        let _owned = presence.attach(std::process::id());
        let resident = presence.snapshot(false).unwrap();
        assert_eq!(resident.rss_bytes, None);
        assert_eq!(resident.peak_rss_bytes, None);
        let resident = presence.snapshot(true).unwrap();
        let current = resident.rss_bytes.unwrap();
        assert!(current > 0);
        assert!(resident.peak_rss_bytes.unwrap() >= current);
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn an_exited_process_is_not_reported_while_its_owner_exists() {
        let mut child = tokio::process::Command::new("sleep")
            .arg("30")
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let presence = WorkerPresence::default();
        let _owned = presence.attach(child.id().unwrap());
        assert!(presence.snapshot(false).is_some());
        child.kill().await.unwrap();
        assert!(presence.snapshot(false).is_none());
    }
}
