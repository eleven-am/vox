use std::{io, time::Duration};

use serde::{Deserialize, Serialize};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    runtime::{Builder, Runtime},
    sync::oneshot,
    time::timeout,
};

use crate::{Config, Error, Result};

const MAX_REPLY_BYTES: u64 = 512 * 1024;
const STARTUP_DEADLINE: Duration = Duration::from_secs(180);
const DECODE_DEADLINE: Duration = Duration::from_secs(20);
const STARTUP_MARKER: &str = "vox-stt: cuda startup complete";

#[derive(Debug, Deserialize, Serialize)]
pub(crate) struct Recognition {
    pub text: String,
    pub tokens: Vec<String>,
    pub offsets: Vec<u32>,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum Reply {
    Ready,
    Transcript(Recognition),
    Failed { reason: String },
}

pub(crate) struct CudaWorker {
    connection: Connection,
    runtime: Runtime,
}

impl CudaWorker {
    pub fn start(config: &Config) -> Result<Self> {
        let runtime = Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(Error::Resource)?;
        let connection = runtime.block_on(async {
            let mut connection = Connection::start(config)?;
            let reply = timeout(STARTUP_DEADLINE, connection.ready()).await;
            match reply {
                Ok(Ok(())) => return Ok(connection),
                Ok(Err(error)) => {
                    connection.stop().await;
                    return Err(error);
                }
                Err(_) => {}
            }
            connection.stop().await;
            Err(Error::Model(
                "CUDA worker failed to report readiness in time".into(),
            ))
        })?;
        Ok(Self {
            connection,
            runtime,
        })
    }

    pub fn recognize(&mut self, audio: &[f32]) -> Result<Recognition> {
        self.runtime.block_on(async {
            let result = timeout(DECODE_DEADLINE, self.connection.recognize(audio)).await;
            match result {
                Ok(result) => result,
                Err(_) => Err(Error::Model("CUDA decode exceeded its deadline".into())),
            }
        })
    }
}

impl Drop for CudaWorker {
    fn drop(&mut self) {
        self.runtime.block_on(self.connection.stop());
    }
}

struct Connection {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    audio_bytes: Vec<u8>,
    _startup_files: tempfile::TempDir,
    cuda_registration: Option<oneshot::Receiver<Result<()>>>,
}

impl Connection {
    fn start(config: &Config) -> Result<Self> {
        let startup_files = tempfile::tempdir().map_err(Error::Resource)?;
        let mut child = Command::new(&config.cuda_worker)
            .arg(&config.parakeet_directory)
            .arg(&config.cuda_warmup_wav)
            .arg(config.cuda_device.to_string())
            .arg(startup_files.path())
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(Error::Resource)?;
        let stderr = child.stderr.take().unwrap();
        let (diagnostics, cuda_registration) = oneshot::channel();
        tokio::spawn(check_registration(stderr, diagnostics));
        Ok(Self {
            input: child.stdin.take().unwrap(),
            output: BufReader::new(child.stdout.take().unwrap()),
            child,
            audio_bytes: Vec::new(),
            _startup_files: startup_files,
            cuda_registration: Some(cuda_registration),
        })
    }

    async fn ready(&mut self) -> Result<()> {
        if !matches!(self.reply().await?, Reply::Ready) {
            return Err(Error::Model(
                "CUDA worker sent an unexpected startup reply".into(),
            ));
        }
        self.cuda_registration
            .take()
            .unwrap()
            .await
            .map_err(|_| Error::Model("CUDA worker did not report provider registration".into()))?
    }

    async fn recognize(&mut self, audio: &[f32]) -> Result<Recognition> {
        self.audio_bytes.clear();
        self.audio_bytes.extend((audio.len() as u32).to_le_bytes());
        self.audio_bytes
            .extend(audio.iter().flat_map(|sample| sample.to_le_bytes()));
        self.input
            .write_all(&self.audio_bytes)
            .await
            .map_err(worker_io)?;
        match self.reply().await? {
            Reply::Transcript(result) if valid_result(&result, audio.len()) => Ok(result),
            _ => Err(Error::Model(
                "CUDA worker sent an invalid transcript reply".into(),
            )),
        }
    }

    async fn reply(&mut self) -> Result<Reply> {
        let mut line = Vec::new();
        (&mut self.output)
            .take(MAX_REPLY_BYTES + 1)
            .read_until(b'\n', &mut line)
            .await
            .map_err(worker_io)?;
        if line.is_empty() {
            return Err(Error::Model("CUDA worker exited without a reply".into()));
        }
        if line.len() as u64 > MAX_REPLY_BYTES || line.last() != Some(&b'\n') {
            return Err(Error::Model(
                "CUDA worker sent an incomplete or oversized reply".into(),
            ));
        }
        match serde_json::from_slice(&line) {
            Ok(Reply::Failed { reason }) => Err(Error::Model(reason)),
            Ok(reply) => Ok(reply),
            Err(error) => Err(Error::Model(format!("invalid CUDA worker reply: {error}"))),
        }
    }

    async fn stop(&mut self) {
        let _ = self.input.shutdown().await;
        let _ = self.child.start_kill();
        let _ = timeout(Duration::from_secs(2), self.child.wait()).await;
    }
}

fn worker_io(error: io::Error) -> Error {
    Error::Model(format!("CUDA worker connection failed: {error}"))
}

async fn check_registration(
    stderr: tokio::process::ChildStderr,
    diagnostics: oneshot::Sender<Result<()>>,
) {
    let mut stderr = BufReader::new(stderr);
    let mut diagnostics = Some(diagnostics);
    let mut rejected = false;
    let mut line = Vec::new();
    while let Ok(count) = (&mut stderr).take(8192).read_until(b'\n', &mut line).await {
        if count == 0 {
            return;
        }
        if let Some(report) = diagnostics.take() {
            let message = String::from_utf8_lossy(&line).to_ascii_lowercase();
            rejected |= count == 8192
                || message.contains("fallback to cpu")
                || message.contains("cuda provider is disabled")
                || message.contains("failed to enable cuda");
            if message.trim() == STARTUP_MARKER {
                let result = if rejected {
                    Err(Error::Model("CUDA provider registration failed".into()))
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

fn valid_result(result: &Recognition, samples: usize) -> bool {
    result.tokens.len() == result.offsets.len()
        && result.offsets.windows(2).all(|pair| pair[0] <= pair[1])
        && result
            .offsets
            .last()
            .is_none_or(|last| *last as usize <= samples)
}

#[path = "parakeet_runtime.rs"]
mod runtime;

#[doc(hidden)]
pub use runtime::run_cuda_worker;
