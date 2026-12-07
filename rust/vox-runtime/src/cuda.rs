use std::{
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

pub const STARTUP_MARKER: &str = "vox: cuda startup complete";
const STARTUP_DEADLINE: Duration = Duration::from_secs(180);
const STOP_DEADLINE: Duration = Duration::from_secs(2);
const MAX_REPLY_BYTES: u64 = 512 * 1024;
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
    Failed { reason: String },
}

pub fn write_reply<T: Serialize>(output: &mut impl Write, reply: &Reply<T>) -> io::Result<()> {
    serde_json::to_writer(&mut *output, reply).map_err(io::Error::other)?;
    output.write_all(b"\n")?;
    output.flush()
}

pub struct Worker {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    registration: Option<oneshot::Receiver<io::Result<()>>>,
    last_stderr: watch::Receiver<Option<String>>,
    startup_files: tempfile::TempDir,
}

impl Worker {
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
        let (stderr_tail, last_stderr) = watch::channel(None);
        tokio::spawn(check_registration(
            child.stderr.take().unwrap(),
            diagnostics,
            stderr_tail,
        ));
        Ok(Self {
            input: child.stdin.take().unwrap(),
            output: BufReader::new(child.stdout.take().unwrap()),
            child,
            startup_files,
            registration: Some(registration),
            last_stderr,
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
            Reply::Failed { reason } => Err(io::Error::other(reason)),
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
        match self.input.write_all(input).await {
            Err(error) if error.kind() == io::ErrorKind::BrokenPipe => {
                Err(self.interrupted_output(error).await)
            }
            result => result,
        }
    }

    async fn interrupted_output(&mut self, error: io::Error) -> io::Error {
        let Ok(Ok(status)) = timeout(Duration::from_millis(100), self.child.wait()).await else {
            return error;
        };
        self.drain_stderr().await;
        self.log_native_failure(&format!("exited ({status})"));
        io::Error::new(error.kind(), format!("{error}; worker exited ({status})"))
    }

    async fn drain_stderr(&mut self) {
        let _ = timeout(Duration::from_millis(50), async {
            while self.last_stderr.changed().await.is_ok() {}
        })
        .await;
    }

    pub async fn stop(&mut self) {
        self.stop_and_reap().await;
    }

    pub async fn stop_and_reap(&mut self) -> bool {
        let _ = self.input.shutdown().await;
        let _ = self.child.start_kill();
        matches!(timeout(STOP_DEADLINE, self.child.wait()).await, Ok(Ok(_)))
    }

    fn log_native_failure(&self, failure: &str) {
        let last = self.last_stderr.borrow();
        match last.as_deref() {
            Some(line) => eprintln!("CUDA worker {failure}; last stderr: {line}"),
            None => eprintln!("CUDA worker {failure}"),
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

async fn check_registration(
    stderr: ChildStderr,
    diagnostics: oneshot::Sender<io::Result<()>>,
    stderr_tail: watch::Sender<Option<String>>,
) {
    let mut stderr = BufReader::new(stderr);
    let mut diagnostics = Some(diagnostics);
    let mut rejected = false;
    let mut line = Vec::new();
    while let Ok(count) = (&mut stderr).take(8192).read_until(b'\n', &mut line).await {
        if count == 0 {
            return;
        }
        let message = String::from_utf8_lossy(&line);
        if !message.trim().is_empty() && message.trim() != STARTUP_MARKER {
            let bounded = message
                .trim()
                .chars()
                .filter(|character| !character.is_control())
                .take(512)
                .collect();
            stderr_tail.send_replace(Some(bounded));
        }
        if let Some(report) = diagnostics.take() {
            let message = message.to_ascii_lowercase();
            rejected |= count == 8192
                || message.contains("fallback to cpu")
                || message.contains("cuda provider is disabled")
                || message.contains("failed to enable cuda");
            if message.trim() == STARTUP_MARKER {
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
        line.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    async fn request_reports_worker_status_after_abrupt_exit() {
        let mut worker = Worker::start(
            Path::new("/bin/sh"),
            vec!["-c".into(), "printf 'vox: cuda startup complete\\n' >&2; printf '{\"status\":\"ready\"}\\n'; read request; printf 'native failure\\n' >&2; exit 23".into()],
        ).await.unwrap();
        let error = worker.request_audio(b"request\n", 12).await.unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
        assert!(error.to_string().contains("23"), "{error}");
        assert_eq!(
            worker.last_stderr.borrow().as_deref(),
            Some("native failure")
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
