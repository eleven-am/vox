//! The worker process and its line-delimited JSON protocol.

use std::{io, path::Path, process::Stdio, time::Duration};

use serde::{de::DeserializeOwned, Deserialize, Serialize};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    time::timeout,
};

use super::context::Context;

const STARTUP_DEADLINE: Duration = Duration::from_secs(30);
const MAX_REPLY_BYTES: u64 = 128 * 1024;

/// A Python worker that answers one JSON request line with one reply line.
pub(crate) struct Bridge {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl Bridge {
    /// Starts `script` with a minimal CPU-only environment rooted beside it,
    /// waiting up to 30 seconds for its ready line.
    pub(crate) async fn start(python: &Path, script: &Path) -> io::Result<Self> {
        let root = script
            .parent()
            .ok_or_else(|| io::Error::other("invalid analysis worker path"))?;
        let mut child = Command::new(python)
            .arg(script)
            .env_clear()
            .env("PATH", "/usr/local/bin:/usr/bin:/bin")
            .env("PYTHONPATH", root.join("src"))
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .env("VOX_HOME", root)
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("VOX_WORKER_PARENT_PID", std::process::id().to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;
        let mut bridge = Self {
            input: child
                .stdin
                .take()
                .ok_or_else(|| io::Error::other("missing worker stdin"))?,
            output: BufReader::new(
                child
                    .stdout
                    .take()
                    .ok_or_else(|| io::Error::other("missing worker stdout"))?,
            ),
            child,
        };
        #[derive(Deserialize)]
        struct Ready {
            ready: bool,
        }
        match timeout(STARTUP_DEADLINE, bridge.receive::<Ready>()).await {
            Ok(Ok(Ready { ready: true })) => Ok(bridge),
            _ => {
                bridge.stop().await;
                Err(io::Error::other("analysis worker did not become ready"))
            }
        }
    }

    /// Asks the worker for the context of the audio file at `path`, which
    /// starts `offset_ms` into the stream.
    pub(super) async fn analyze(
        &mut self,
        path: &Path,
        offset_ms: u64,
        recording: bool,
    ) -> io::Result<Context> {
        self.request(
            &serde_json::json!({"path": path, "offset_ms": offset_ms, "recording": recording}),
        )
        .await
    }

    /// Sends one request line and reads one reply of at most 128 KiB.
    pub(crate) async fn request<T: DeserializeOwned>(
        &mut self,
        request: &impl Serialize,
    ) -> io::Result<T> {
        let mut request = serde_json::to_vec(request).map_err(io::Error::other)?;
        request.push(b'\n');
        self.input.write_all(&request).await?;
        self.receive().await
    }

    async fn receive<T: DeserializeOwned>(&mut self) -> io::Result<T> {
        let mut line = Vec::new();
        (&mut self.output)
            .take(MAX_REPLY_BYTES + 1)
            .read_until(b'\n', &mut line)
            .await?;
        if line.len() as u64 > MAX_REPLY_BYTES || line.last() != Some(&b'\n') {
            return Err(io::Error::other(
                "analysis worker reply is incomplete or too large",
            ));
        }
        serde_json::from_slice(&line).map_err(io::Error::other)
    }

    /// Kills the worker and waits up to two seconds for it to exit.
    pub(crate) async fn stop(&mut self) {
        let _ = self.child.start_kill();
        let _ = timeout(Duration::from_secs(2), self.child.wait()).await;
    }
}
