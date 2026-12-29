//! Final speech bounds for uploaded and streamed recordings.

use std::sync::Arc;

use super::Silero;
use crate::{parakeet::PARAKEET_STEP, Error, Result};

/// Word offsets can differ by one encoder step and one Silero frame.
pub(crate) const END_TOLERANCE: u64 = PARAKEET_STEP + Silero::FRAME_SAMPLES as u64;

/// Returns the file-relative end of speech if Silero detects a trailing pause.
/// Running the CPU detector once at EOF keeps it off the GPU and async workers.
pub(super) async fn speech_end(
    silero: Arc<Silero>,
    audio: Vec<f32>,
    offset: u64,
) -> Result<Option<u64>> {
    tokio::task::spawn_blocking(move || {
        let length = audio.len() as u64;
        let end = silero.last_speech_end(audio)?;
        Ok(end
            .filter(|&sample| sample < length)
            .map(|sample| offset + sample))
    })
    .await
    .map_err(|error| Error::Model(format!("final speech detection failed: {error}")))?
}
