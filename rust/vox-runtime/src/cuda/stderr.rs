//! Reads a worker's stderr: the startup check that the CUDA provider
//! registered, and a bounded tail of recent lines for failure reports.

use std::{collections::VecDeque, io};

use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, BufReader},
    process::ChildStderr,
    sync::{oneshot, watch},
};

use super::STARTUP_MARKER;

/// Lines of stderr kept for a failure report.
pub(super) const STDERR_TAIL_LINES: usize = 8;
/// Characters kept from each stderr line.
pub(super) const STDERR_LINE_CHARS: usize = 512;
const MAX_STDERR_READ_BYTES: u64 = 8192;

/// Reads `stderr` until it closes.
///
/// Before [`STARTUP_MARKER`], any line reporting a CPU fallback or a disabled
/// CUDA provider, or any oversized line, makes `registration` an error; the
/// marker then resolves it. Every other line is trimmed, stripped of control
/// characters, bounded to [`STDERR_LINE_CHARS`] and pushed onto `tail`, which
/// keeps the last [`STDERR_TAIL_LINES`]. The rest of an oversized line is
/// discarded.
pub(super) async fn monitor_stderr(
    stderr: ChildStderr,
    registration: oneshot::Sender<io::Result<()>>,
    tail: watch::Sender<VecDeque<String>>,
) {
    let mut stderr = BufReader::new(stderr);
    let mut registration = Some(registration);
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
            remember(&tail, &message);
        }
        if let Some(report) = registration.take() {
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
                registration = Some(report);
            }
        }
    }
}

fn remember(tail: &watch::Sender<VecDeque<String>>, message: &str) {
    let bounded: String = message
        .trim()
        .chars()
        .filter(|character| !character.is_control())
        .take(STDERR_LINE_CHARS)
        .collect();
    if bounded.is_empty() {
        return;
    }
    tail.send_modify(|tail| {
        if tail.len() == STDERR_TAIL_LINES {
            tail.pop_front();
        }
        tail.push_back(bounded);
    });
}
