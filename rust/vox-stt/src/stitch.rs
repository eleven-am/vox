use std::ops::Range;

use crate::{parakeet::Recognition, Error, Result, TranscriptSegment, TranscriptWord, SAMPLE_RATE};

const ANCHOR_TOLERANCE: u64 = SAMPLE_RATE as u64 / 4;
pub(crate) const OVERLAP_SAMPLES: usize = SAMPLE_RATE as usize;

pub(crate) struct Window {
    recognition: Recognition,
    start: u64,
    end: u64,
    keep_from: usize,
}

impl Window {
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
        let mut word_end = 0;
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
            let duration = self
                .recognition
                .durations
                .get(index)
                .copied()
                .unwrap_or_default();
            word_end = (self.start + u64::from(*offset) + u64::from(duration)).min(self.end);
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
            timestamps.push(word.timestamp(start, next_start));
        }
        timestamps
    }
}

struct Word<'a> {
    range: Range<usize>,
    position: u64,
    end: u64,
    text: &'a str,
}

impl Word<'_> {
    fn timestamp(&self, segment_start: u64, segment_end: u64) -> TranscriptWord {
        let start_sample = self
            .position
            .clamp(segment_start.min(segment_end), segment_end);
        TranscriptWord {
            text: self.text[self.range.clone()].into(),
            start_sample,
            end_sample: self.end.clamp(start_sample, segment_end),
        }
    }

    fn key(&self) -> String {
        self.text[self.range.clone()]
            .trim_matches(|character: char| character.is_ascii_punctuation())
            .to_lowercase()
    }
}

#[derive(Default)]
pub(crate) struct Stitcher {
    previous: Option<Window>,
    committed_through: u64,
    word_timestamps: bool,
}

impl Stitcher {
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

    pub fn recording(word_timestamps: bool) -> Self {
        Self {
            word_timestamps,
            ..Self::default()
        }
    }

    pub fn push(&mut self, mut next: Window) -> Result<Option<TranscriptSegment>> {
        let Some(previous) = self.previous.take() else {
            self.previous = Some(next);
            return Ok(None);
        };
        let previous_words = previous.words()?;
        let next_words = next.words()?;
        let seam = choose_seam(&previous, &next, &previous_words, &next_words);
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

struct Seam {
    previous_until: usize,
    next_from: usize,
    position: u64,
}

fn choose_seam(previous: &Window, next: &Window, left: &[Word<'_>], right: &[Word<'_>]) -> Seam {
    let middle = next.start + (previous.end - next.start) / 2;
    if let Some((left_anchor, right_anchor)) =
        shared_anchor(left, right, next.start..previous.end, middle)
    {
        return Seam {
            previous_until: left_anchor.range.start,
            next_from: right_anchor.range.start,
            position: right_anchor.position,
        };
    }
    Seam {
        previous_until: boundary(left, middle, previous.recognition.text.len()),
        next_from: boundary(right, middle, next.recognition.text.len()),
        position: middle,
    }
}

fn boundary(words: &[Word<'_>], position: u64, end: usize) -> usize {
    words
        .iter()
        .find(|word| word.position >= position)
        .map_or(end, |word| word.range.start)
}

fn shared_anchor<'a, 'b>(
    left: &'a [Word<'a>],
    right: &'b [Word<'b>],
    overlap: Range<u64>,
    middle: u64,
) -> Option<(&'a Word<'a>, &'b Word<'b>)> {
    let mut best = None;
    let mut best_score = (u64::MAX, u64::MAX);
    for (index, word) in left
        .iter()
        .enumerate()
        .filter(|(_, word)| overlap.contains(&word.position))
    {
        for (other_index, other) in right
            .iter()
            .enumerate()
            .filter(|(_, word)| overlap.contains(&word.position))
        {
            let distance = word.position.abs_diff(other.position);
            if distance > ANCHOR_TOLERANCE || !equivalent(word, other) {
                continue;
            }
            let before = index
                .checked_sub(1)
                .zip(other_index.checked_sub(1))
                .is_some_and(|(a, b)| {
                    equivalent(&left[a], &right[b])
                        && overlap.contains(&left[a].position)
                        && overlap.contains(&right[b].position)
                });
            let after = left
                .get(index + 1)
                .zip(right.get(other_index + 1))
                .is_some_and(|(a, b)| {
                    equivalent(a, b)
                        && overlap.contains(&a.position)
                        && overlap.contains(&b.position)
                });
            let unique = !left
                .iter()
                .enumerate()
                .any(|(i, candidate)| i != index && equivalent(candidate, other))
                && !right
                    .iter()
                    .enumerate()
                    .any(|(i, candidate)| i != other_index && equivalent(word, candidate));
            if !(before || after || unique) {
                continue;
            }
            let score = (distance, other.position.abs_diff(middle));
            if score < best_score {
                best_score = score;
                best = Some((word, other));
            }
        }
    }
    best
}

fn equivalent(left: &Word<'_>, right: &Word<'_>) -> bool {
    left.position.abs_diff(right.position) <= ANCHOR_TOLERANCE
        && !left.key().is_empty()
        && left.key() == right.key()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window(tokens: &[(&str, u32)], start: u64, end: u64) -> Window {
        Window::from_recognition(
            Recognition {
                text: tokens
                    .iter()
                    .map(|(text, _)| *text)
                    .collect::<String>()
                    .trim()
                    .into(),
                tokens: tokens.iter().map(|(token, _)| token.to_string()).collect(),
                offsets: tokens.iter().map(|(_, time)| *time).collect(),
                durations: Vec::new(),
            },
            start,
            end,
        )
    }

    #[test]
    fn a_single_word_crossing_the_midpoint_is_neither_duplicated_nor_lost() {
        for (first, second) in [(7_200, 8_800), (8_800, 7_200)] {
            let mut stitcher = Stitcher::default();
            assert!(stitcher
                .push(window(
                    &[("before", 100), (" hello", 16_000 + first)],
                    0,
                    32_000
                ))
                .unwrap()
                .is_none());
            let first = stitcher
                .push(window(
                    &[("hello", second), (" after", 19_000)],
                    16_000,
                    40_000,
                ))
                .unwrap()
                .unwrap();
            let second = stitcher.finish().unwrap().unwrap();
            assert_eq!(
                (first.text.as_str(), second.text.as_str()),
                ("before", "hello after")
            );
            assert_eq!(first.end_sample, second.start_sample);
        }
    }

    #[test]
    fn two_deliberate_occurrences_survive_an_overlap() {
        let mut stitcher = Stitcher::recording(true);
        stitcher
            .push(window(
                &[("before", 100), (" go", 20_000), (" go", 28_000)],
                0,
                32_000,
            ))
            .unwrap();
        let first = stitcher
            .push(window(
                &[("go", 4_000), (" go", 12_000), (" after", 20_000)],
                16_000,
                40_000,
            ))
            .unwrap()
            .unwrap();
        let second = stitcher.finish().unwrap().unwrap();
        assert_eq!(
            format!("{} {}", first.text, second.text),
            "before go go after"
        );
        let words: Vec<_> = first
            .words
            .iter()
            .chain(&second.words)
            .map(|word| (word.text.as_str(), word.start_sample))
            .collect();
        assert_eq!(
            words,
            [
                ("before", 100),
                ("go", 20_000),
                ("go", 28_000),
                ("after", 36_000)
            ]
        );
    }

    #[test]
    fn final_window_reports_subword_bounds_without_a_second_decode() {
        let mut stitcher = Stitcher::recording(true);
        let mut recognized = window(&[("Para", 400), ("keet", 1600), (" works", 2400)], 0, 3200);
        recognized.recognition.durations = vec![1000, 1000, 1200];
        stitcher.push(recognized).unwrap();
        let segment = stitcher.finish().unwrap().unwrap();
        assert_eq!(
            segment.words,
            [
                TranscriptWord {
                    text: "Parakeet".into(),
                    start_sample: 400,
                    end_sample: 2400
                },
                TranscriptWord {
                    text: "works".into(),
                    start_sample: 2400,
                    end_sample: 3200
                },
            ]
        );
    }
}
