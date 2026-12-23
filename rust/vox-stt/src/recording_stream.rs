//! Transcription of a recording uploaded in frames over a stream.
//!
//! [`RecordingStream`] decodes each frame, feeds the 16 kHz audio to the
//! recording windows at fixed chunk boundaries independent of frame sizes,
//! and reports progress whenever a chunk completes.

use std::time::{Duration, Instant};

use tokio::time::timeout;

use crate::{
    recording::RecordingWindows, scheduler::Admission, stitch::OVERLAP_SAMPLES, Error,
    RecordingFormat, RecordingOptions, RecordingSummary, Result, TranscriptSegment,
    MAX_WINDOW_SAMPLES, SAMPLE_RATE,
};

mod input;

use input::Input;

/// Largest frame, in bytes, a recording stream accepts.
pub const MAX_RECORDING_STREAM_FRAME_BYTES: usize = 8 * 1024 * 1024;
const CHUNK_WORK_LIMIT: Duration = Duration::from_secs(60);

/// How a recording stream's frames are encoded.
#[derive(Clone, Copy)]
pub enum RecordingStreamFormat {
    /// Raw little-endian mono PCM16 at this sample rate, 8 to 192 kHz.
    Pcm16(u32),
    /// Each frame is a self-contained file in this container format.
    Encoded(RecordingFormat),
}

/// How far a recording stream has got.
#[derive(Debug, PartialEq, Eq)]
pub struct RecordingProgress {
    /// 16 kHz samples received so far.
    pub uploaded_samples: u64,
    /// 16 kHz samples whose transcript is final, excluding the overlap the
    /// next chunk shares.
    pub processed_samples: u64,
    /// Chunks completed so far.
    pub chunks_completed: u64,
}

/// A recording being uploaded and transcribed frame by frame. It holds a
/// recording admission until finished or dropped.
pub struct RecordingStream {
    input: Input,
    windows: RecordingWindows,
    bytes_left: u64,
    uploaded: u64,
    next_boundary: u64,
    stride: u64,
    overlap: u64,
    completed: u64,
    processing: Duration,
}

impl RecordingStream {
    pub(crate) fn new(
        admission: Admission,
        byte_limit: u64,
        format: RecordingStreamFormat,
        chunk_ms: u32,
        overlap_ms: u32,
        options: RecordingOptions,
    ) -> Result<Self> {
        if !(1000..=120_000).contains(&chunk_ms) || overlap_ms > 10_000 || overlap_ms >= chunk_ms {
            return Err(Error::InvalidAudio(
                "invalid recording stream chunk or overlap",
            ));
        }
        let input = Input::new(format)?;
        let chunk = chunk_ms as usize * SAMPLE_RATE as usize / 1000;
        let overlap = overlap_ms as usize * SAMPLE_RATE as usize / 1000;
        let window = chunk.min(MAX_WINDOW_SAMPLES);
        let window_overlap = overlap.min(OVERLAP_SAMPLES).min(window / 2);
        Ok(Self {
            input,
            windows: RecordingWindows::new(admission, options, window, window_overlap),
            bytes_left: byte_limit,
            uploaded: 0,
            next_boundary: chunk as u64,
            stride: (chunk - overlap) as u64,
            overlap: overlap as u64,
            completed: 0,
            processing: Duration::ZERO,
        })
    }

    /// Decodes one frame, transcribes every chunk it completes and passes
    /// their segments to `emit`.
    ///
    /// Returns progress if a chunk completed. Fails if the frame or the whole
    /// upload exceeds its byte limit, the frame is malformed or too long, its
    /// processing takes over a minute, or the scheduler closes.
    pub async fn submit(
        &mut self,
        data: &[u8],
        emit: impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<Option<RecordingProgress>> {
        if data.len() > MAX_RECORDING_STREAM_FRAME_BYTES {
            return Err(Error::InvalidAudio(
                "recording audio frame exceeds its byte limit",
            ));
        }
        self.bytes_left =
            self.bytes_left
                .checked_sub(data.len() as u64)
                .ok_or(Error::InvalidAudio(
                    "recording exceeds the configured byte limit",
                ))?;
        if data.is_empty() {
            return Ok(None);
        }
        let mut closed = self.windows.closed();
        tokio::select! {
            _ = closed.wait_for(|closed| *closed) => Err(Error::Closed),
            result = timeout(CHUNK_WORK_LIMIT, self.decode_and_process(data, emit)) =>
                result.map_err(|_| Error::InvalidAudio("recording frame processing timed out"))?,
        }
    }

    async fn decode_and_process(
        &mut self,
        data: &[u8],
        mut emit: impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<Option<RecordingProgress>> {
        let samples = self.input.decode(data, self.windows.hold_slot()).await?;
        self.push_samples(&samples, &mut emit).await
    }

    async fn push_samples(
        &mut self,
        mut samples: &[f32],
        emit: &mut impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<Option<RecordingProgress>> {
        let started = Instant::now();
        let previous_completed = self.completed;
        while !samples.is_empty() {
            let remaining = (self.next_boundary - self.uploaded) as usize;
            let count = samples.len().min(remaining);
            self.windows.push(&samples[..count], &mut *emit).await?;
            self.uploaded += count as u64;
            samples = &samples[count..];
            if self.uploaded < self.next_boundary {
                continue;
            }
            if self.windows.decoded_samples() < self.next_boundary {
                self.windows.commit_pending(&mut *emit).await?;
            }
            self.completed += 1;
            self.next_boundary += self.stride;
        }
        self.processing += started.elapsed();
        if self.completed == previous_completed {
            return Ok(None);
        }
        Ok(Some(RecordingProgress {
            uploaded_samples: self.uploaded,
            processed_samples: self.next_boundary - self.stride - self.overlap,
            chunks_completed: self.completed,
        }))
    }

    /// Transcribes the remaining audio, passes its segments to `emit` and
    /// returns the recording's summary with the total processing time.
    pub async fn finish(
        mut self,
        mut emit: impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<(RecordingSummary, Duration)> {
        let mut closed = self.windows.closed();
        let result = async {
            let tail = self.input.flush();
            self.push_samples(&tail, &mut emit).await?;
            let started = Instant::now();
            let summary = self.windows.finish(emit).await?;
            Ok((summary, self.processing + started.elapsed()))
        };
        tokio::select! {
            _ = closed.wait_for(|closed| *closed) => Err(Error::Closed),
            result = timeout(CHUNK_WORK_LIMIT, result) =>
                result.map_err(|_| Error::InvalidAudio("recording finalization timed out"))?,
        }
    }
}

#[cfg(test)]
#[path = "recording_stream_tests.rs"]
mod tests;
