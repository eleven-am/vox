//! A CUDA worker process: starting it, confirming its CUDA provider, and
//! stopping and reaping it. Its requests live in [`exchange`].

use std::{
    collections::VecDeque, ffi::OsString, fs, future::Future, io, path::Path, process::Stdio,
    time::Duration,
};

use serde_json::Value;
use tokio::{
    io::{AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::{oneshot, watch},
    time::timeout,
};

use super::{
    headroom::{self, DeviceMemory},
    protocol::Reply,
    residency::{self, WorkerPresence},
    stderr::monitor_stderr,
};

mod exchange;
mod startup_report;

const STARTUP_DEADLINE: Duration = Duration::from_secs(180);
const STOP_DEADLINE: Duration = Duration::from_secs(2);

/// A CUDA worker process spoken to over stdin and stdout.
///
/// The worker receives its arguments plus a private startup directory, must
/// print [`super::STARTUP_MARKER`] on stderr and reply [`Reply::Ready`] within
/// three minutes, and then answers one reply per request. A rejected request
/// surfaces as a [`super::recovery::Refusal::Rejected`] error, a worker
/// failure as [`super::recovery::Refusal::Failed`]. Dropping the worker kills its process.
pub struct Worker {
    child: Option<Child>,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    registration: Option<oneshot::Receiver<io::Result<()>>>,
    stderr_tail: watch::Receiver<VecDeque<String>>,
    startup_files: tempfile::TempDir,
    resident: Option<residency::Instance>,
    runtime: tokio::runtime::Handle,
}

impl Worker {
    /// Starts a worker like [`Worker::start`] and reports it through
    /// `presence` until its process is reaped.
    pub async fn start_tracked(
        executable: &Path,
        args: Vec<OsString>,
        device: u32,
        presence: &WorkerPresence,
    ) -> io::Result<Self> {
        let mut worker = Self::start(executable, args, device).await?;
        if let Some(pid) = worker.child.as_ref().and_then(Child::id) {
            worker.resident = Some(presence.attach(pid));
        }
        Ok(worker)
    }

    /// Spawns `executable` and waits for it to become ready on CUDA `device`.
    ///
    /// The worker receives `args`, then `device` as its CUDA device index,
    /// then its private startup directory.
    ///
    /// Fails if the worker exits, replies with anything but ready, reports a
    /// CUDA provider that did not register, or misses the startup deadline.
    /// The process is then stopped. The device's free and total memory, or why
    /// they could not be measured, is logged and carried in the error; the
    /// worker's recent stderr is only logged.
    pub async fn start(executable: &Path, args: Vec<OsString>, device: u32) -> io::Result<Self> {
        Self::start_measuring(executable, args, device, headroom::device_memory).await
    }

    async fn start_measuring<Measure, Measurement>(
        executable: &Path,
        args: Vec<OsString>,
        device: u32,
        measure: Measure,
    ) -> io::Result<Self>
    where
        Measure: FnOnce(u32) -> Measurement,
        Measurement: Future<Output = io::Result<DeviceMemory>>,
    {
        let mut worker = Self::spawn(executable, args, device)?;
        let (error, failure) = match timeout(STARTUP_DEADLINE, worker.ready()).await {
            Ok(Ok(())) => {
                worker.clear_profiles();
                return Ok(worker);
            }
            Ok(Err(error)) => (error, "startup failed"),
            Err(elapsed) => (
                io::Error::new(io::ErrorKind::TimedOut, elapsed),
                "startup timed out",
            ),
        };
        let reaped = worker.stop_and_reap().await;
        worker.drain_stderr().await;
        let report = startup_report::describe(device, measure(device).await, reaped);
        worker.log_native_failure(&format!("{failure} ({report})"));
        Err(io::Error::new(error.kind(), format!("{error}; {report}")))
    }

    fn spawn(executable: &Path, args: Vec<OsString>, device: u32) -> io::Result<Self> {
        let startup_files = tempfile::tempdir()?;
        let mut child = Command::new(executable)
            .args(args)
            .arg(device.to_string())
            .arg(startup_files.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()?;
        let (diagnostics, registration) = oneshot::channel();
        let (stderr_writer, stderr_tail) = watch::channel(VecDeque::new());
        tokio::spawn(monitor_stderr(
            child.stderr.take().unwrap(),
            diagnostics,
            stderr_writer,
        ));
        Ok(Self {
            input: child.stdin.take().unwrap(),
            output: BufReader::new(child.stdout.take().unwrap()),
            child: Some(child),
            startup_files,
            registration: Some(registration),
            stderr_tail,
            resident: None,
            runtime: tokio::runtime::Handle::current(),
        })
    }

    async fn ready(&mut self) -> io::Result<()> {
        match self.receive::<Value>().await? {
            Reply::Ready => self
                .registration
                .take()
                .unwrap()
                .await
                .map_err(io::Error::other)?,
            _ => Err(io::Error::other(
                "CUDA worker sent an unexpected startup reply",
            )),
        }
    }

    async fn drain_stderr(&mut self) {
        let _ = timeout(Duration::from_millis(50), async {
            while self.stderr_tail.changed().await.is_ok() {}
        })
        .await;
    }

    /// Closes the worker's input and kills its process.
    pub async fn stop(&mut self) {
        self.stop_and_reap().await;
    }

    /// Closes the worker's input, kills its process and returns whether the
    /// process was reaped within two seconds.
    pub async fn stop_and_reap(&mut self) -> bool {
        let _ = self.input.shutdown().await;
        let Some(child) = self.child.as_mut() else {
            return true;
        };
        let _ = child.start_kill();
        let stopped = matches!(timeout(STOP_DEADLINE, child.wait()).await, Ok(Ok(_)));
        if stopped {
            self.child.take();
            self.resident.take();
        }
        stopped
    }

    fn log_native_failure(&self, failure: &str) {
        let tail = self
            .stderr_tail
            .borrow()
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(" | ");
        if tail.is_empty() {
            tracing::error!("CUDA worker {failure}");
        } else {
            tracing::error!("CUDA worker {failure}; recent stderr: {tail}");
        }
    }

    fn clear_profiles(&self) {
        if let Ok(files) = fs::read_dir(self.startup_files.path()) {
            for entry in files.flatten() {
                if entry.path().extension().is_some_and(|ext| ext == "json") {
                    let _ = fs::remove_file(entry.path());
                }
            }
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let Some(mut child) = self.child.take() else {
            return;
        };
        let _ = child.start_kill();
        if let Some(resident) = self.resident.take() {
            reap_in_background(&self.runtime, child, resident);
        }
    }
}

fn reap_in_background(
    runtime: &tokio::runtime::Handle,
    mut child: Child,
    resident: residency::Instance,
) {
    runtime.spawn(async move {
        while child.wait().await.is_err() && resident.is_running() {
            let _ = child.start_kill();
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    });
}

#[cfg(test)]
#[path = "worker_tests.rs"]
mod tests;
