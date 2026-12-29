//! Recognizing recorded audio in fixed overlapping windows and stitching the
//! results into transcript segments.

use std::sync::Arc;

use tokio::sync::{watch, OwnedSemaphorePermit};

use super::RecordingSummary;
use crate::{
    context_audio::RecordingCapture,
    scheduler::Admission,
    stitch::{Stitcher, Window},
    Error, RecordingOptions, Result, TranscriptSegment, SAMPLE_RATE,
};

const MIN_DECODE_SAMPLES: usize = SAMPLE_RATE as usize / 4;

/// The window being filled, the stitcher, and the running summary of one recording.
pub(crate) struct RecordingWindows {
    admission: Admission,
    stitcher: Stitcher,
    context: Option<RecordingCapture>,
    start_capture: bool,
    summary: RecordingSummary,
    pub(super) audio: Vec<f32>,
    pub(super) window_samples: usize,
    overlap_samples: usize,
    file_history: Option<Vec<f32>>,
    offset: u64,
}

impl RecordingWindows {
    pub(crate) fn closed(&self) -> watch::Receiver<bool> {
        self.admission.closed()
    }

    pub(crate) fn hold_slot(&self) -> Arc<OwnedSemaphorePermit> {
        self.admission.hold_slot()
    }

    pub(crate) fn new(
        admission: Admission,
        options: RecordingOptions,
        window_samples: usize,
        overlap_samples: usize,
    ) -> Self {
        Self {
            admission,
            stitcher: Stitcher::recording(options.word_timestamps),
            context: None,
            start_capture: options.capture_context,
            summary: RecordingSummary {
                duration_samples: 0,
                missing_word_durations: false,
                segments: 0,
                context_audio: None,
            },
            audio: Vec::with_capacity(window_samples),
            window_samples,
            overlap_samples,
            file_history: None,
            offset: 0,
        }
    }

    pub(crate) async fn push(
        &mut self,
        mut samples: &[f32],
        mut emit: impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<()> {
        while !samples.is_empty() {
            let take = samples.len().min(self.window_samples - self.audio.len());
            self.audio.extend_from_slice(&samples[..take]);
            samples = &samples[take..];
            if self.audio.len() == self.window_samples {
                self.advance(&mut emit).await?;
            }
        }
        Ok(())
    }

    /// Commits a full file window and retains samples that EOF may need.
    pub(super) async fn commit(
        &mut self,
        emit: &mut impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<()> {
        self.file_history.get_or_insert_with(Vec::new);
        self.advance(emit).await
    }

    async fn advance(
        &mut self,
        emit: &mut impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<()> {
        self.decode(emit).await?;
        let step = self.audio.len() - self.overlap_samples;
        let passed = self.audio.drain(..step);
        if let Some(history) = &mut self.file_history {
            history.clear();
            history.extend(passed);
        }
        self.offset += step as u64;
        Ok(())
    }

    fn anchor_at_eof(&mut self) {
        let Some(history) = self.file_history.take() else {
            return;
        };
        let pending = self.audio.len();
        if self.offset + pending as u64 <= self.summary.duration_samples {
            return;
        }
        let needed = self.window_samples - pending;
        self.audio.resize(self.window_samples, 0.0);
        self.audio.copy_within(..pending, needed);
        self.audio[..needed].copy_from_slice(&history[history.len() - needed..]);
        self.offset -= needed as u64;
    }

    pub(crate) fn decoded_samples(&self) -> u64 {
        self.summary.duration_samples
    }

    pub(crate) async fn commit_pending(
        &mut self,
        mut emit: impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<()> {
        self.advance(&mut emit).await
    }

    async fn decode(
        &mut self,
        emit: &mut impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<()> {
        let end = self.offset + self.audio.len() as u64;
        if end <= self.summary.duration_samples {
            return Ok(());
        }
        let mut samples = self.audio.clone();
        if std::mem::take(&mut self.start_capture) {
            self.context = RecordingCapture::start().await;
        }
        if let Some(context) = self.context.take() {
            match context.append(self.offset, samples).await {
                Ok((capture, decode)) => {
                    self.context = capture;
                    samples = decode;
                }
                Err(_) => samples = self.audio.clone(),
            }
        }
        samples.resize(samples.len().max(MIN_DECODE_SAMPLES), 0.0);
        let decoded = self.admission.decode_recording(samples).await?;
        self.summary.missing_word_durations |=
            !decoded.text.trim().is_empty() && decoded.durations.is_empty();
        let window = Window::from_recognition(decoded, self.offset, end);
        if let Some(segment) = self.stitcher.push(window)? {
            emit(segment)?;
            self.summary.segments += 1;
        }
        self.summary.duration_samples = end;
        Ok(())
    }

    pub(crate) async fn finish(
        mut self,
        mut emit: impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<RecordingSummary> {
        let multi_window_file = self.file_history.is_some();
        self.anchor_at_eof();
        self.decode(&mut emit).await?;
        if self.summary.duration_samples == 0 {
            return Err(Error::InvalidAudio("recording contains no decoded audio"));
        }
        let last = if multi_window_file {
            self.stitcher.finish_file(&self.audio)?
        } else {
            self.stitcher.finish()?
        };
        if let Some(segment) = last {
            emit(segment)?;
            self.summary.segments += 1;
        }
        if let Some(context) = self.context {
            self.summary.context_audio = context.finish().await;
        }
        Ok(self.summary)
    }
}
