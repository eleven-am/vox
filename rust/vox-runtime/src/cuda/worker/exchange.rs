//! Requests to a running CUDA worker and the replies they read back.

use std::{io, time::Duration};

use serde::de::DeserializeOwned;
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt},
    time::timeout,
};

use super::Worker;
use crate::cuda::{
    protocol::{decode_reply, Reply, MAX_REPLY_BYTES},
    recovery,
};

impl Worker {
    pub(super) async fn receive<T: DeserializeOwned>(&mut self) -> io::Result<Reply<T>> {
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

    /// Sends one encoded request and returns the output of its reply.
    pub async fn request<T: DeserializeOwned>(&mut self, input: &[u8]) -> io::Result<T> {
        self.send(input).await?;
        match self.receive().await? {
            Reply::Output { output } => Ok(output),
            _ => Err(io::Error::other(
                "CUDA worker sent an unexpected inference reply",
            )),
        }
    }

    /// Sends one encoded request whose reply is a sample count followed by
    /// that many little-endian `f32` samples, and returns the samples.
    ///
    /// Fails if the count is zero or above `max_samples`, or if the worker
    /// exits during the payload.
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
            .as_chunks::<4>()
            .0
            .iter()
            .map(|sample| f32::from_le_bytes(*sample))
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
}
