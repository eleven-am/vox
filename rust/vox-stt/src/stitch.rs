//! Stitching overlapping recognition windows into non-overlapping transcript
//! segments.
//!
//! Regular recording windows overlap by one second; the EOF window may
//! overlap more. The seam between two windows (`seam`) is placed at a word
//! both recognized in the overlap, or at the overlap's midpoint.

mod seam;

use std::ops::Range;

use crate::{parakeet::Recognition, Error, Result, TranscriptSegment, TranscriptWord, SAMPLE_RATE};

/// One Parakeet timing step, in 16 kHz samples.
pub(crate) const PARAKEET_STEP: u64 = SAMPLE_RATE as u64 * 80 / 1000;
/// How far apart two recognitions of the same word may be placed.
const ANCHOR_TOLERANCE: u64 = SAMPLE_RATE as u64 / 4;
/// How much consecutive recognition windows overlap.
pub(crate) const OVERLAP_SAMPLES: usize = SAMPLE_RATE as usize;

/// One recognized window on the session's sample clock.
pub(crate) struct Window {
    recognition: Recognition,
    start: u64,
    end: u64,
    keep_from: usize,
}

impl Window {
    /// The window `recognition` covers, from sample `start` to `end`.
    pub fn from_recognition(recognition: Recognition, start: u64, end: u64) -> Self {
        Self {
            recognition,
            start,
            end,
            keep_from: 0,
        }
    }

    pub(crate) fn into_segment(self, word_timestamps: bool) -> Result<Option<TranscriptSegment>> {
        let words = if word_timestamps {
            self.words()?
        } else {
            Vec::new()
        };
        Ok(self.segment(self.recognition.text.len(), self.start, self.end, &words))
    }

    fn words(&self) -> Result<Vec<Word<'_>>> {
        let mut words = Vec::new();
        let mut cursor = 0;
        let mut start = 0;
        let mut position = 0;
        let mut word_end = None;
        let text = &self.recognition.text;
        for (index, (token, offset)) in self
            .recognition
            .tokens
            .iter()
            .zip(&self.recognition.offsets)
            .enumerate()
        {
            let token_text = token.trim_start();
            let after_space = text.len() - text[cursor..].trim_start().len();
            let boundary = token_text != token || after_space != cursor;
            if boundary && cursor > start {
                words.push(Word {
                    range: start..cursor,
                    position,
                    end: word_end,
                    text,
                });
            }
            if boundary || cursor == 0 {
                start = after_space;
                position = (self.start + u64::from(*offset)).min(self.end);
            }
            if !text[after_space..].starts_with(token_text) {
                return Err(Error::Model(
                    "recording token text does not align with the transcript".into(),
                ));
            }
            word_end = self.recognition.durations.get(index).map(|duration| {
                (self.start + u64::from(*offset) + u64::from(*duration)).min(self.end)
            });
            cursor = after_space + token_text.len();
        }
        if cursor != text.len() {
            return Err(Error::Model(
                "recording transcript has no token alignment".into(),
            ));
        }
        if cursor > start {
            words.push(Word {
                range: start..cursor,
                position,
                end: word_end,
                text,
            });
        }
        Ok(words)
    }

    fn segment(
        &self,
        keep_until: usize,
        start_sample: u64,
        end_sample: u64,
        words: &[Word<'_>],
    ) -> Option<TranscriptSegment> {
        let text = self
            .recognition
            .text
            .get(self.keep_from..keep_until)?
            .trim();
        if text.is_empty() {
            return None;
        }
        Some(TranscriptSegment {
            text: text.into(),
            start_sample,
            end_sample,
            words: self.committed_words(words, keep_until, start_sample, end_sample),
        })
    }

    /// Emits all retained word timings or none if any retained end is unknown.
    fn committed_words(
        &self,
        words: &[Word<'_>],
        keep_until: usize,
        start: u64,
        end: u64,
    ) -> Vec<TranscriptWord> {
        let mut selected = words
            .iter()
            .filter(|word| word.range.start >= self.keep_from && word.range.end <= keep_until)
            .peekable();
        let mut timestamps = Vec::new();
        while let Some(word) = selected.next() {
            let next_start = selected.peek().map_or(end, |next| next.position.min(end));
            let Some(timestamp) = word.timestamp(start, next_start) else {
                return Vec::new();
            };
            timestamps.push(timestamp);
        }
        timestamps
    }
}

struct Word<'a> {
    range: Range<usize>,
    position: u64,
    end: Option<u64>,
    text: &'a str,
}

impl Word<'_> {
    fn timestamp(&self, segment_start: u64, segment_end: u64) -> Option<TranscriptWord> {
        let start_sample = self
            .position
            .clamp(segment_start.min(segment_end), segment_end);
        Some(TranscriptWord {
            text: self.text[self.range.clone()].into(),
            start_sample,
            end_sample: self.end?.clamp(start_sample, segment_end),
        })
    }

    fn key(&self) -> String {
        self.text[self.range.clone()]
            .trim_matches(|character: char| character.is_ascii_punctuation())
            .to_lowercase()
    }
}

/// Joins consecutive windows, committing each segment once its successor fixes the seam.
#[derive(Default)]
pub(crate) struct Stitcher {
    previous: Option<Window>,
    committed_through: u64,
    word_timestamps: bool,
}

impl Stitcher {
    /// A stitcher whose first segment starts at `start_sample`.
    pub fn starting_at(start_sample: u64) -> Self {
        Self {
            previous: None,
            committed_through: start_sample,
            word_timestamps: false,
        }
    }

    pub(crate) fn with_word_timestamps(mut self, enabled: bool) -> Self {
        self.word_timestamps = enabled;
        self
    }

    /// A stitcher for a recording, which starts at sample zero.
    pub fn recording(word_timestamps: bool) -> Self {
        Self {
            word_timestamps,
            ..Self::default()
        }
    }

    /// Adds the next window and returns the segment committed before its seam.
    pub fn push(&mut self, mut next: Window) -> Result<Option<TranscriptSegment>> {
        let Some(previous) = self.previous.take() else {
            self.previous = Some(next);
            return Ok(None);
        };
        let previous_words = previous.words()?;
        let next_words = next.words()?;
        let overlap = next.start.max(self.committed_through)..previous.end;
        let seam = seam::choose(
            overlap,
            seam::AlignedWindow {
                window: &previous,
                words: &previous_words,
            },
            seam::AlignedWindow {
                window: &next,
                words: &next_words,
            },
        );
        let committed = previous.segment(
            seam.previous_until,
            self.committed_through,
            seam.position,
            if self.word_timestamps {
                &previous_words
            } else {
                &[]
            },
        );
        self.committed_through = seam.position;
        next.keep_from = seam.next_from;
        self.previous = Some(next);
        Ok(committed)
    }

    /// Returns the segment after the last seam, or None if no text remains.
    /// Without a speech end the transcript is unchanged. Otherwise words
    /// starting in the final pause are omitted and the last retained word
    /// is clipped only if it overruns the boundary by more than the tolerance.
    pub(crate) fn finish_recording(
        self,
        speech_end: Option<u64>,
        end_tolerance: u64,
    ) -> Result<Option<TranscriptSegment>> {
        let Some(signal_end) = speech_end else {
            return self.finish();
        };
        let Some(window) = self.previous else {
            return Ok(None);
        };
        let mut words = window.words()?;
        let keep_until = words
            .iter()
            .find(|word| word.position >= signal_end)
            .map_or(window.recognition.text.len(), |word| word.range.start);
        if let Some(last) = words
            .iter_mut()
            .rev()
            .find(|word| word.range.end <= keep_until)
        {
            if last
                .end
                .is_some_and(|end| end.saturating_sub(signal_end) > end_tolerance)
            {
                last.end = Some(signal_end);
            }
        }
        Ok(window.segment(
            keep_until,
            self.committed_through,
            window.end,
            if self.word_timestamps { &words } else { &[] },
        ))
    }

    /// Returns the segment left after the last seam.
    pub fn finish(self) -> Result<Option<TranscriptSegment>> {
        let Some(window) = self.previous else {
            return Ok(None);
        };
        let words = if self.word_timestamps {
            window.words()?
        } else {
            Vec::new()
        };
        Ok(window.segment(
            window.recognition.text.len(),
            self.committed_through,
            window.end,
            &words,
        ))
    }
}

#[cfg(test)]
#[path = "stitch_tests.rs"]
mod tests;
