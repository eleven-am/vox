//! Long silences inside a decode window: cutting them before decoding and
//! mapping token positions back afterwards.

use std::{collections::VecDeque, ops::Range};

use crate::{parakeet::Recognition, SAMPLE_RATE};

const MIN_GAP_SAMPLES: u64 = SAMPLE_RATE as u64 * 2;
const SPEECH_PADDING: u64 = SAMPLE_RATE as u64 * 3 / 10;

/// The long silences between utterances, cut from decode windows.
#[derive(Default)]
pub(super) struct SpeechGaps {
    last_speech_end: Option<u64>,
    cuts: Vec<Range<u64>>,
}

impl SpeechGaps {
    /// Records a speech span, noting the silence since the previous one as a
    /// cut if it lasted two seconds or more, and forgets cuts before
    /// `window_start`.
    pub fn observe(&mut self, speech: Range<u64>, window_start: u64) {
        self.cuts.retain(|cut| cut.start >= window_start);
        if let Some(previous_end) = self.last_speech_end {
            if speech.start.saturating_sub(previous_end) >= MIN_GAP_SAMPLES {
                self.cuts
                    .push(previous_end + SPEECH_PADDING..speech.start - SPEECH_PADDING);
            }
        }
        self.last_speech_end = Some(speech.end);
    }

    /// Forgets all speech and cuts.
    pub fn reset(&mut self) {
        self.last_speech_end = None;
        self.cuts.clear();
    }

    /// The audio of `span` with the cuts inside it removed, where `audio`
    /// starts at sample `head`, and the offsets to map recognized tokens back.
    pub fn prepare(&self, audio: &VecDeque<f32>, head: u64, span: Range<u64>) -> DecodeAudio {
        let mut samples = Vec::new();
        let mut offsets = OriginalOffsets::default();
        let mut cursor = span.start;
        for cut in &self.cuts {
            if cut.start < cursor || cut.end > span.end {
                continue;
            }
            samples.extend(audio.range((cursor - head) as usize..(cut.start - head) as usize));
            offsets.add_cut(samples.len() as u32, (cut.end - cut.start) as u32);
            cursor = cut.end;
        }
        samples.extend(audio.range((cursor - head) as usize..(span.end - head) as usize));
        DecodeAudio { samples, offsets }
    }
}

/// Audio to decode and how to map its sample positions back to the session.
pub(super) struct DecodeAudio {
    /// The audio with its silences cut.
    pub samples: Vec<f32>,
    /// Where the cuts were made.
    pub offsets: OriginalOffsets,
}

impl DecodeAudio {
    /// Audio decoded as it is, with no cuts.
    pub fn unchanged(samples: Vec<f32>) -> Self {
        Self {
            samples,
            offsets: OriginalOffsets::default(),
        }
    }
}

/// The cuts made in a decode window, for mapping positions back.
#[derive(Default)]
pub(super) struct OriginalOffsets {
    cuts: Vec<Removal>,
}

struct Removal {
    at: u32,
    removed_through: u32,
}

impl OriginalOffsets {
    fn add_cut(&mut self, at: u32, length: u32) {
        let previous = self.cuts.last().map_or(0, |cut| cut.removed_through);
        self.cuts.push(Removal {
            at,
            removed_through: previous + length,
        });
    }

    /// Maps `recognition`'s token offsets and durations from the cut audio
    /// back onto the uncut window.
    pub fn restore(&self, recognition: &mut Recognition) {
        if self.cuts.is_empty() {
            return;
        }
        for (index, offset) in recognition.offsets.iter_mut().enumerate() {
            let original_start = self.position(*offset, true);
            if let Some(duration) = recognition.durations.get_mut(index) {
                let original_end = self.position((*offset).saturating_add(*duration), false);
                *duration = original_end.saturating_sub(original_start);
            }
            *offset = original_start;
        }
    }

    fn position(&self, offset: u32, include_cut: bool) -> u32 {
        let cuts = self
            .cuts
            .partition_point(|cut| cut.at < offset || (include_cut && cut.at == offset));
        offset
            + self.cuts[..cuts]
                .last()
                .map_or(0, |cut| cut.removed_through)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortening_an_internal_gap_preserves_both_edges_and_leaves_short_gaps_alone() {
        let rate = u64::from(SAMPLE_RATE);
        let audio: VecDeque<_> = (0..7 * rate).map(|sample| sample as f32).collect();
        let mut gaps = SpeechGaps::default();
        gaps.observe(rate..2 * rate, rate);
        gaps.observe(4 * rate..5 * rate, rate);
        gaps.observe(6 * rate..7 * rate, rate);
        let decoded = gaps.prepare(&audio, 0, rate..7 * rate);
        let kept_before = (2 * rate + SPEECH_PADDING - rate) as usize;
        let kept_after = (4 * rate - SPEECH_PADDING) as f32;
        assert_eq!(decoded.samples.len() as u64, 4 * rate + 2 * SPEECH_PADDING);
        assert_eq!(decoded.samples[0], rate as f32);
        assert_eq!(
            decoded.samples[kept_before - 1],
            (2 * rate + SPEECH_PADDING - 1) as f32
        );
        assert_eq!(decoded.samples[kept_before], kept_after);
        assert_eq!(decoded.samples.last(), Some(&((7 * rate - 1) as f32)));
        assert!(decoded.samples.contains(&((5 * rate + rate / 2) as f32)));
    }

    #[test]
    fn tokens_including_cut_boundaries_are_restored_to_the_original_sample_clock() {
        let rate = SAMPLE_RATE;
        let audio = std::iter::repeat_n(0.0, (8 * rate) as usize).collect();
        let mut gaps = SpeechGaps::default();
        gaps.observe(0..rate.into(), 0);
        gaps.observe((3 * rate).into()..(4 * rate).into(), 0);
        gaps.observe((7 * rate).into()..(8 * rate).into(), 0);
        let decoded = gaps.prepare(&audio, 0, 0..(8 * rate).into());
        let first = rate + rate * 3 / 10;
        let second = 4 * rate + rate * 3 / 10 - rate * 14 / 10;
        let mut recognition = Recognition {
            text: String::new(),
            tokens: Vec::new(),
            offsets: vec![
                0,
                first - 2,
                first - 1,
                first,
                second,
                decoded.samples.len() as u32,
            ],
            durations: vec![0, 3, 1, 16, 16, 0],
        };
        decoded.offsets.restore(&mut recognition);
        assert_eq!(
            recognition.offsets,
            [
                0,
                first - 2,
                first - 1,
                rate * 27 / 10,
                rate * 67 / 10,
                8 * rate
            ]
        );
        assert_eq!(recognition.durations, [0, rate * 14 / 10 + 3, 1, 16, 16, 0]);
    }

    #[test]
    fn cuts_outside_a_rolled_window_or_from_a_previous_turn_are_not_used() {
        let rate = u64::from(SAMPLE_RATE);
        let audio = std::iter::repeat_n(0.0, (5 * rate) as usize).collect();
        let mut gaps = SpeechGaps::default();
        gaps.observe(0..rate, 0);
        gaps.observe(4 * rate..5 * rate, 0);
        assert_eq!(
            gaps.prepare(&audio, 0, 3 * rate..5 * rate).samples.len() as u64,
            2 * rate
        );
        gaps.reset();
        assert_eq!(
            gaps.prepare(&audio, 0, 0..5 * rate).samples.len() as u64,
            5 * rate
        );
    }
}
