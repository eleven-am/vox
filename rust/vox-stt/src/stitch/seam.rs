//! Choosing where two overlapping windows hand over to each other.

use std::ops::Range;

use super::{Stitcher, Window, Word, ANCHOR_TOLERANCE};

/// Where the previous window's text ends, where the next window's begins,
/// and the sample they meet at.
pub(super) struct Seam {
    pub(super) previous_until: usize,
    pub(super) next_from: usize,
    pub(super) position: u64,
}

impl Stitcher {
    /// Seams at a word both windows recognized in the uncommitted overlap,
    /// or at the overlap's midpoint if they share no eligible word.
    pub(super) fn choose_seam(
        &self,
        previous: &Window,
        next: &Window,
        left: &[Word<'_>],
        right: &[Word<'_>],
    ) -> Seam {
        let overlap = next.start.max(self.committed_through)..previous.end;
        let middle = overlap.start + overlap.end.saturating_sub(overlap.start) / 2;
        let keep_from = left.partition_point(|word| word.range.start < previous.keep_from);
        let left = &left[keep_from..];
        if let Some((left_anchor, right_anchor)) = shared_anchor(left, right, overlap, middle) {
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
    use crate::{parakeet::Recognition, SAMPLE_RATE};

    use super::*;

    const SECOND: u64 = SAMPLE_RATE as u64;
    const EARLY: u64 = 14 * SECOND + SECOND / 8;
    const LATE: u64 = 15 * SECOND - SECOND / 8;
    const TAIL: u64 = 29 * SECOND + SECOND / 100;

    fn recognized_window(start: u64, end: u64, words: &[(&str, u64)]) -> Window {
        let tokens: Vec<_> = words
            .iter()
            .enumerate()
            .map(|(index, (text, _))| {
                if index == 0 {
                    text.to_string()
                } else {
                    format!(" {text}")
                }
            })
            .collect();
        let recognition = Recognition {
            text: tokens.concat(),
            tokens,
            offsets: words
                .iter()
                .map(|(_, position)| (position - start) as u32)
                .collect(),
            durations: vec![1; words.len()],
        };
        Window::from_recognition(recognition, start, end)
    }

    #[test]
    fn an_eof_anchor_cannot_reopen_previously_committed_text() {
        let mut stitcher = Stitcher::recording(true);
        assert!(stitcher
            .push(recognized_window(0, 15 * SECOND, &[("late", LATE)]))
            .unwrap()
            .is_none());
        assert!(stitcher
            .push(recognized_window(
                14 * SECOND,
                29 * SECOND,
                &[("early", EARLY), ("late", LATE)],
            ))
            .unwrap()
            .is_none());
        let final_window = recognized_window(
            TAIL - 15 * SECOND + 1,
            TAIL + 1,
            &[("early", EARLY), ("late", LATE + 1), ("tail", TAIL)],
        );
        assert!(stitcher.push(final_window).unwrap().is_none());
        let final_segment = stitcher.finish().unwrap().unwrap();
        assert_eq!(final_segment.text, "late tail");
        assert_eq!(final_segment.words[0].start_sample, LATE + 1);
    }
}
