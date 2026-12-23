//! Audio the session decodes beside the turn windows: interruption-evidence
//! scans, partials of the speech in progress, and pause previews.

use std::time::Instant;

use super::Segmenter;
use crate::{
    live::{
        decoded::RecognizedWindow, decoder::PartialSpan, events::EvidenceRequest,
        evidence::EvidenceScan, window::PreviewDraft, VAD_LOOKBACK,
    },
    SAMPLE_RATE,
};

impl Segmenter {
    /// The preview of `window`, when previews are on and it is the open pause's.
    pub(in crate::live) fn preview(&self, window: &RecognizedWindow) -> Option<PreviewDraft> {
        if !self.mode.turn_previews || window.pause != self.active_pause {
            return None;
        }
        window.preview()
    }

    /// The next evidence scan for `request` and its audio, once enough speech arrived.
    pub(in crate::live) fn evidence_audio(
        &self,
        request: EvidenceRequest,
    ) -> Option<(EvidenceScan, Vec<f32>)> {
        let start = self
            .speech_start
            .filter(|sample| *sample == request.speech_start)?;
        let cursor = self.real_samples - self.pending.len() as u64;
        let scan = self.evidence.ready(request, cursor)?;
        let head = cursor - self.audio.len() as u64;
        let lower = start.saturating_sub(VAD_LOOKBACK as u64).max(head);
        let upper = start + scan.attempt.required_samples();
        if lower >= upper {
            return None;
        }
        Some((
            scan,
            self.audio
                .range((lower - head) as usize..(upper - head) as usize)
                .copied()
                .collect(),
        ))
    }

    /// The audio for the next partial, when the partial cadence is due.
    pub(in crate::live) fn partial_audio(&mut self) -> Option<(PartialSpan, Vec<f32>)> {
        let cadence = self.mode.partials?;
        let speech_start = self.speech_start?;
        let cursor = self.real_samples - self.pending.len() as u64;
        if cursor.saturating_sub(speech_start) < cadence.window_samples
            || cursor.saturating_sub(self.last_partial_end.unwrap_or(speech_start))
                < cadence.stride_samples
        {
            return None;
        }
        let head = cursor - self.audio.len() as u64;
        let onset = speech_start.saturating_sub(VAD_LOOKBACK as u64);
        let start = cursor
            .saturating_sub(cadence.window_samples + 300 * u64::from(SAMPLE_RATE) / 1000)
            .max(onset)
            .max(head);
        let samples = self
            .audio
            .range((start - head) as usize..)
            .copied()
            .collect();
        self.last_partial_end = Some(cursor);
        Some((
            PartialSpan {
                start_sample: start,
                end_sample: cursor,
                speech_start,
                word_timestamps: self.mode.word_timestamps,
                started: Instant::now(),
            },
            samples,
        ))
    }
}
