//! Recognizing recorded audio in fixed overlapping windows and stitching the
//! results into transcript segments.

use std::sync::Arc;

use tokio::sync::{watch, OwnedSemaphorePermit};

use super::{tail, RecordingJob, RecordingSummary, Silero, END_TOLERANCE};
use crate::{
    context_audio::RecordingCapture,
    scheduler::Admission,
    stitch::{Stitcher, Window},
    Error, Result, TranscriptSegment, SAMPLE_RATE,
};

const MIN_DECODE_SAMPLES: usize = SAMPLE_RATE as usize / 4;

/// The window being filled, the stitcher, and the running summary of one recording.
pub(crate) struct RecordingWindows {
    admission: Admission,
    silero: Arc<Silero>,
    stitcher: Stitcher,
    context: Option<RecordingCapture>,
    start_capture: bool,
    summary: RecordingSummary,
    pub(super) audio: Vec<f32>,
    pub(super) window_samples: usize,
    overlap_samples: usize,
    history: Vec<f32>,
    offset: u64,
}

impl RecordingWindows {
    pub(crate) fn closed(&self) -> watch::Receiver<bool> {
        self.admission.closed()
    }

    pub(crate) fn hold_slot(&self) -> Arc<OwnedSemaphorePermit> {
        self.admission.hold_slot()
    }

    pub(crate) fn new(job: RecordingJob, window_samples: usize, overlap_samples: usize) -> Self {
        Self {
            admission: job.admission,
            silero: job.silero,
            stitcher: Stitcher::recording(job.options.word_timestamps),
            context: None,
            start_capture: job.options.capture_context,
            summary: RecordingSummary {
                duration_samples: 0,
                segments: 0,
                context_audio: None,
            },
            audio: Vec::with_capacity(window_samples),
            window_samples,
            overlap_samples,
            history: Vec::new(),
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
                self.commit_pending(&mut emit).await?;
            }
        }
        Ok(())
    }

    pub(crate) fn decoded_samples(&self) -> u64 {
        self.summary.duration_samples
    }

    /// Decodes pending audio, emits the segment before the new seam, and
    /// retains the overlap for the next window. Any stream checkpoint can
    /// be the final decode, so it gets full context before progress is sent.
    /// Fails if decoding, stitching or the caller's segment handler fails.
    pub(crate) async fn commit_pending(
        &mut self,
        mut emit: impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<()> {
        self.anchor_window();
        self.decode(&mut emit).await?;
        let step = self.audio.len() - self.overlap_samples;
        self.history.clear();
        self.history.extend(self.audio.drain(..step));
        self.offset += step as u64;
        Ok(())
    }

    /// Restores up to one real window, including on an already decoded EOF.
    /// The duration guard in `decode` avoids a second decode of those samples.
    fn anchor_window(&mut self) {
        let pending = self.audio.len();
        let needed = (self.window_samples - pending).min(self.history.len());
        self.audio.resize(pending + needed, 0.0);
        self.audio.copy_within(..pending, needed);
        self.audio[..needed].copy_from_slice(&self.history[self.history.len() - needed..]);
        self.offset -= needed as u64;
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
        self.anchor_window();
        self.decode(&mut emit).await?;
        if self.summary.duration_samples == 0 {
            return Err(Error::InvalidAudio("recording contains no decoded audio"));
        }
        let end = tail::speech_end(self.silero, self.audio, self.offset).await?;
        if let Some(segment) = self.stitcher.finish_recording(end, END_TOLERANCE)? {
            emit(segment)?;
            self.summary.segments += 1;
        }
        if let Some(context) = self.context {
            self.summary.context_audio = context.finish().await;
        }
        Ok(self.summary)
    }
}
