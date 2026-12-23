use std::{
    collections::VecDeque,
    ffi::OsString,
    fs::{self, File},
    io::{self, Write},
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};

use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStderr, ChildStdin, ChildStdout, Command},
    sync::{oneshot, watch},
    time::timeout,
};

pub mod headroom;
pub mod model_assets;
pub mod recovery;
pub mod reference;
mod residency;

pub use residency::{status_kib, ResidentWorker, WorkerPresence};

pub const STARTUP_MARKER: &str = "vox: cuda startup complete";
pub const MAX_SYNTHESIS_SECONDS: u32 = 30;
const STARTUP_DEADLINE: Duration = Duration::from_secs(180);
const STOP_DEADLINE: Duration = Duration::from_secs(2);
const MAX_REPLY_BYTES: u64 = 512 * 1024;
const MAX_STDERR_READ_BYTES: u64 = 8192;
const STDERR_TAIL_LINES: usize = 8;
const STDERR_LINE_CHARS: usize = 512;
const COMPUTE_FAMILIES: &[&str] = &[
    "MatMul",
    "Conv",
    "Gemm",
    "Attention",
    "LSTM",
    "GRU",
    "RNN",
    "Fft",
];

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Reply<T> {
    Ready,
    Output { output: T },
    Rejected { reason: String },
    Failed { reason: String },
}

pub fn write_reply<T: Serialize>(output: &mut impl Write, reply: &Reply<T>) -> io::Result<()> {
    serde_json::to_writer(&mut *output, reply).map_err(io::Error::other)?;
    output.write_all(b"\n")?;
    output.flush()
}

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
    pub async fn start_tracked(
        executable: &Path,
        args: Vec<OsString>,
        presence: &WorkerPresence,
    ) -> io::Result<Self> {
        let mut worker = Self::start(executable, args).await?;
        if let Some(pid) = worker.child.as_ref().and_then(Child::id) {
            worker.resident = Some(presence.attach(pid));
        }
        Ok(worker)
    }

    pub async fn start(executable: &Path, args: Vec<OsString>) -> io::Result<Self> {
        let mut worker = Self::spawn(executable, args)?;
        let result = timeout(STARTUP_DEADLINE, worker.ready()).await;
        match result {
            Ok(Ok(())) => {
                worker.clear_profiles();
                Ok(worker)
            }
            Ok(Err(error)) => {
                worker.stop().await;
                worker.drain_stderr().await;
                worker.log_native_failure("startup failed");
                Err(error)
            }
            Err(error) => {
                worker.stop().await;
                worker.drain_stderr().await;
                worker.log_native_failure("startup timed out");
                Err(io::Error::new(io::ErrorKind::TimedOut, error))
            }
        }
    }

    fn spawn(executable: &Path, args: Vec<OsString>) -> io::Result<Self> {
        let startup_files = tempfile::tempdir()?;
        let mut child = Command::new(executable)
            .args(args)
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

    async fn receive<T: DeserializeOwned>(&mut self) -> io::Result<Reply<T>> {
        let mut line = Vec::new();
        (&mut self.output)
            .take(MAX_REPLY_BYTES + 1)
            .read_until(b'\n', &mut line)
            .await?;
        let reply = match decode_reply(&line) {
            Ok(reply) => reply,
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                return Err(self.interrupted_output(error).await);
            }
            Err(error) => return Err(error),
        };
        match reply {
            Reply::Rejected { reason } => {
                Err(io::Error::other(recovery::Refusal::Rejected(reason)))
            }
            Reply::Failed { reason } => Err(io::Error::other(recovery::Refusal::Failed(reason))),
            reply => Ok(reply),
        }
    }

    pub async fn request<T: DeserializeOwned>(&mut self, input: &[u8]) -> io::Result<T> {
        self.send(input).await?;
        match self.receive().await? {
            Reply::Output { output } => Ok(output),
            _ => Err(io::Error::other(
                "CUDA worker sent an unexpected inference reply",
            )),
        }
    }

    pub async fn request_audio(
        &mut self,
        input: &[u8],
        max_samples: usize,
    ) -> io::Result<Vec<f32>> {
        self.send(input).await?;
        let samples = match self.receive::<usize>().await? {
            Reply::Output { output } if (1..=max_samples).contains(&output) => output,
            _ => return Err(io::Error::other("CUDA worker sent an invalid audio length")),
        };
        let mut bytes = vec![0; samples * 4];
        if let Err(error) = self.output.read_exact(&mut bytes).await {
            if error.kind() == io::ErrorKind::UnexpectedEof {
                return Err(self
                    .interrupted_output(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "CUDA worker closed during PCM payload",
                    ))
                    .await);
            }
            return Err(error);
        }
        Ok(bytes
            .chunks_exact(4)
            .map(|sample| f32::from_le_bytes(sample.try_into().unwrap()))
            .collect())
    }

    async fn send(&mut self, input: &[u8]) -> io::Result<()> {
        if let Some(resident) = &self.resident {
            resident.used();
        }
        match self.input.write_all(input).await {
            Err(error) if error.kind() == io::ErrorKind::BrokenPipe => {
                Err(self.interrupted_output(error).await)
            }
            result => result,
        }
    }

    async fn interrupted_output(&mut self, error: io::Error) -> io::Error {
        let Some(child) = self.child.as_mut() else {
            return error;
        };
        let Ok(Ok(status)) = timeout(Duration::from_millis(100), child.wait()).await else {
            return error;
        };
        self.drain_stderr().await;
        self.log_native_failure(&format!("exited ({status})"));
        io::Error::new(error.kind(), format!("{error}; worker exited ({status})"))
    }

    async fn drain_stderr(&mut self) {
        let _ = timeout(Duration::from_millis(50), async {
            while self.stderr_tail.changed().await.is_ok() {}
        })
        .await;
    }

    pub async fn stop(&mut self) {
        self.stop_and_reap().await;
    }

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

fn decode_reply<T: DeserializeOwned>(line: &[u8]) -> io::Result<Reply<T>> {
    if line.len() as u64 > MAX_REPLY_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "CUDA worker reply header exceeded its byte limit",
        ));
    }
    if line.last() != Some(&b'\n') {
        let message = if line.is_empty() {
            "CUDA worker closed before the reply header"
        } else {
            "CUDA worker sent a truncated reply header"
        };
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, message));
    }
    serde_json::from_slice(line).map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}

async fn monitor_stderr(
    stderr: ChildStderr,
    diagnostics: oneshot::Sender<io::Result<()>>,
    stderr_tail: watch::Sender<VecDeque<String>>,
) {
    let mut stderr = BufReader::new(stderr);
    let mut diagnostics = Some(diagnostics);
    let mut rejected = false;
    let mut discarding_stderr_line = false;
    let mut line = Vec::new();
    loop {
        line.clear();
        let Ok(count) = (&mut stderr)
            .take(MAX_STDERR_READ_BYTES)
            .read_until(b'\n', &mut line)
            .await
        else {
            return;
        };
        if count == 0 {
            return;
        }
        let oversized = count as u64 == MAX_STDERR_READ_BYTES && line.last() != Some(&b'\n');
        if std::mem::replace(&mut discarding_stderr_line, oversized) {
            continue;
        }
        let message = String::from_utf8_lossy(&line);
        let startup_complete = !oversized && message.trim() == STARTUP_MARKER;
        if !startup_complete {
            let bounded: String = message
                .trim()
                .chars()
                .filter(|character| !character.is_control())
                .take(STDERR_LINE_CHARS)
                .collect();
            if !bounded.is_empty() {
                stderr_tail.send_modify(|tail| {
                    if tail.len() == STDERR_TAIL_LINES {
                        tail.pop_front();
                    }
                    tail.push_back(bounded);
                });
            }
        }
        if let Some(report) = diagnostics.take() {
            let message = message.to_ascii_lowercase();
            rejected |= oversized
                || message.contains("fallback to cpu")
                || message.contains("cuda provider is disabled")
                || message.contains("failed to enable cuda");
            if startup_complete {
                let result = if rejected {
                    Err(io::Error::other("CUDA provider registration failed"))
                } else {
                    Ok(())
                };
                let _ = report.send(result);
            } else {
                diagnostics = Some(report);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn detaching_the_reaper_does_not_hide_a_worker_before_exit() {
        let child = Command::new("sleep")
            .arg("1")
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let presence = WorkerPresence::default();
        let resident = presence.attach(child.id().unwrap());
        reap_in_background(&tokio::runtime::Handle::current(), child, resident);
        assert!(presence.snapshot(false).is_some());
        timeout(Duration::from_secs(5), async {
            while presence.snapshot(false).is_some() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
    }

    #[test]
    fn reply_failures_distinguish_worker_exit_truncation_and_oversize() {
        let closed = decode_reply::<usize>(b"").unwrap_err();
        assert_eq!(closed.kind(), io::ErrorKind::UnexpectedEof);
        assert!(closed.to_string().contains("closed before"));
        let incomplete = decode_reply::<usize>(b"{\"status\":\"output\"").unwrap_err();
        assert_eq!(incomplete.kind(), io::ErrorKind::UnexpectedEof);
        assert!(incomplete.to_string().contains("truncated"));
        let oversized = decode_reply::<usize>(&vec![0; MAX_REPLY_BYTES as usize + 1]).unwrap_err();
        assert_eq!(oversized.kind(), io::ErrorKind::InvalidData);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn request_preserves_native_diagnostics_after_abrupt_exit() {
        let mut worker = Worker::start(
            Path::new("/bin/sh"),
            vec![
                "-c".into(),
                r#"
                printf 'vox: cuda startup complete\n' >&2
                printf '{"status":"ready"}\n'
                read request
                i=0
                while [ "$i" -lt 7 ]; do
                    printf 'setup %s\n' "$i" >&2
                    i=$((i + 1))
                done
                printf 'native allocation failed\n' >&2
                printf 'native context%016000d continuation\n' 0 >&2
                printf 'fatal runtime error: foreign exception\n' >&2
                exit 23
            "#
                .into(),
            ],
        )
        .await
        .unwrap();
        let error = worker.request_audio(b"request\n", 12).await.unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
        assert!(error.to_string().contains("23"), "{error}");
        assert!(!error.to_string().contains("native allocation failed"));
        let tail = worker.stderr_tail.borrow();
        assert_eq!(tail.len(), STDERR_TAIL_LINES);
        assert_eq!(tail.front().unwrap(), "setup 2");
        assert_eq!(tail[STDERR_TAIL_LINES - 3], "native allocation failed");
        let context = &tail[STDERR_TAIL_LINES - 2];
        assert!(context.starts_with("native context"));
        assert!(!context.contains("continuation"));
        assert_eq!(context.len(), STDERR_LINE_CHARS);
        assert_eq!(
            tail.back().unwrap(),
            "fatal runtime error: foreign exception"
        );
    }
}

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

pub fn checked_asset(path: &Path, expected_digest: &str) -> io::Result<String> {
    let filename = path
        .to_str()
        .filter(|value| !value.contains('\0'))
        .ok_or_else(|| io::Error::other("model asset path is not a valid native string"))?;
    if !fs::metadata(path)?.is_file() {
        return Err(io::Error::other("model asset is not a regular file"));
    }
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    io::copy(&mut file, &mut digest)?;
    if format!("{:x}", digest.finalize()) != expected_digest {
        return Err(io::Error::other(format!(
            "unexpected checksum for {filename}"
        )));
    }
    Ok(filename.into())
}

pub fn provider(
    directory: &Path,
    device: u32,
    arena_bytes: u64,
    profile: bool,
) -> io::Result<String> {
    let mut options = format!(
        "device_id={device}\ngpu_mem_limit={arena_bytes}\narena_extend_strategy=kSameAsRequested\n"
    );
    if profile {
        options.push_str(&format!(
            "ProfilingFilePrefix={}\n",
            directory.join("placement").display()
        ));
    }
    let path = directory.join("cuda.conf");
    fs::write(&path, options)?;
    Ok(format!("cuda:{}", path.display()))
}

pub fn verify_placement(directory: &Path, stages: usize) -> io::Result<()> {
    let mut traces = 0;
    for entry in fs::read_dir(directory)? {
        let path: PathBuf = entry?.path();
        if path.extension().is_none_or(|ext| ext != "json") {
            continue;
        }
        verify_trace(serde_json::from_reader(File::open(&path)?).map_err(io::Error::other)?)?;
        traces += 1;
    }
    if traces != stages {
        return Err(io::Error::other(format!(
            "expected {stages} CUDA stage traces, found {traces}"
        )));
    }
    Ok(())
}

fn verify_trace(events: Vec<Value>) -> io::Result<()> {
    let mut cuda_compute = false;
    for event in events.iter().filter(|event| event["cat"] == "Node") {
        let Some(operator) = event["args"]["op_name"].as_str() else {
            continue;
        };
        if !COMPUTE_FAMILIES
            .iter()
            .any(|family| operator.contains(family))
        {
            continue;
        }
        if event["args"]["provider"] != "CUDAExecutionProvider" {
            return Err(io::Error::other(format!(
                "operator {operator} fell back from CUDA"
            )));
        }
        cuda_compute = true;
    }
    if !cuda_compute {
        return Err(io::Error::other("model stage did not run compute on CUDA"));
    }
    Ok(())
}
