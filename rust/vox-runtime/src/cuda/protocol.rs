//! The reply line a CUDA worker writes for each startup or request.

use std::io::{self, Write};

use serde::{de::DeserializeOwned, Deserialize, Serialize};

/// Largest reply header, in bytes, Vox reads from a worker.
pub(super) const MAX_REPLY_BYTES: u64 = 512 * 1024;

/// One newline-terminated JSON reply from a CUDA worker.
#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Reply<T> {
    /// Startup finished and the worker accepts requests.
    Ready,
    /// The request succeeded with this output.
    Output {
        /// The request's result.
        output: T,
    },
    /// The worker refused this request and stays usable.
    Rejected {
        /// Why the request was refused.
        reason: String,
    },
    /// The worker failed and must be replaced.
    Failed {
        /// Why the worker failed.
        reason: String,
    },
}

/// Writes `reply` as one JSON line and flushes it.
pub fn write_reply<T: Serialize>(output: &mut impl Write, reply: &Reply<T>) -> io::Result<()> {
    serde_json::to_writer(&mut *output, reply).map_err(io::Error::other)?;
    output.write_all(b"\n")?;
    output.flush()
}

/// Parses one reply line read with a limit of `MAX_REPLY_BYTES + 1`.
///
/// An empty or unterminated line is `UnexpectedEof`, so the caller can tell a
/// worker exit from malformed or oversized output, which is `InvalidData`.
pub(super) fn decode_reply<T: DeserializeOwned>(line: &[u8]) -> io::Result<Reply<T>> {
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
}
