//! Choosing where two overlapping windows hand over to each other.

use std::ops::Range;

use super::{Window, Word, ANCHOR_TOLERANCE};
use crate::parakeet::PARAKEET_STEP;

/// A window paired with the words aligned to its original token text.
pub(super) struct AlignedWindow<'a> {
    pub(super) window: &'a Window,
    pub(super) words: &'a [Word<'a>],
}

/// Where the previous window's text ends, where the next window's begins,
/// and the sample they meet at.
pub(super) struct Seam {
    pub(super) previous_until: usize,
    pub(super) next_from: usize,
    pub(super) position: u64,
}

/// Seams at a word both windows recognized in the uncommitted overlap,
/// or at the overlap midpoint if they share no eligible word.
pub(super) fn choose(
    overlap: Range<u64>,
    previous: AlignedWindow<'_>,
    next: AlignedWindow<'_>,
) -> Seam {
    let middle = overlap.start + overlap.end.saturating_sub(overlap.start) / 2;
    let keep_from = previous
        .words
        .partition_point(|word| word.range.start < previous.window.keep_from);
    let left = &previous.words[keep_from..];
    let right = next.words;
    if let Some((left_anchor, right_anchor)) = shared_anchor(left, right, overlap, middle) {
        return Seam {
            previous_until: left_anchor.range.start,
            next_from: right_anchor.range.start,
            position: right_anchor.position,
        };
    }
    Seam {
        previous_until: boundary(left, middle, previous.window.recognition.text.len()),
        next_from: boundary(right, middle, next.window.recognition.text.len()),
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
    let mut best_score = (u64::MAX, u64::MAX, u64::MAX);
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
            if !equivalent(word, other)
                || !unambiguous((left, index), (right, other_index), &overlap)
            {
                continue;
            }
            let distance = word.position.abs_diff(other.position);
            let score = (
                distance.saturating_sub(PARAKEET_STEP),
                other.position.abs_diff(middle),
                distance,
            );
            if score < best_score {
                best_score = score;
                best = Some((word, other));
            }
        }
    }
    best
}

fn unambiguous(
    (left, index): (&[Word<'_>], usize),
    (right, other_index): (&[Word<'_>], usize),
    overlap: &Range<u64>,
) -> bool {
    let neighbors = |(a, b): (&Word<'_>, &Word<'_>)| {
        overlap.contains(&a.position) && overlap.contains(&b.position) && equivalent(a, b)
    };
    let before = left[..index]
        .last()
        .zip(right[..other_index].last())
        .is_some_and(neighbors);
    let after = left
        .get(index + 1)
        .zip(right.get(other_index + 1))
        .is_some_and(neighbors);
    before
        || after
        || (unique(left, index, &right[other_index]) && unique(right, other_index, &left[index]))
}

fn unique(words: &[Word<'_>], index: usize, target: &Word<'_>) -> bool {
    !words
        .iter()
        .enumerate()
        .any(|(i, candidate)| i != index && equivalent(candidate, target))
}

fn equivalent(left: &Word<'_>, right: &Word<'_>) -> bool {
    left.position.abs_diff(right.position) <= ANCHOR_TOLERANCE
        && !left.key().is_empty()
        && left.key() == right.key()
}

#[cfg(test)]
mod tests {
    use crate::{parakeet::Recognition, stitch::Stitcher, SAMPLE_RATE};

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
        assert_eq!(
            final_segment.text, "late tail",
            "text after the committed seam at {LATE}"
        );
        assert_eq!(
            final_segment.words[0].start_sample,
            LATE + 1,
            "start after the committed seam at {LATE}"
        );
    }

    #[test]
    fn large_overlaps_prefer_central_words_within_one_timing_step() {
        let mut stitcher = Stitcher::recording(true);
        let edge = 4 * SECOND;
        let center = 9 * SECOND;
        let shift = SECOND / 25;
        stitcher
            .push(recognized_window(
                0,
                15 * SECOND,
                &[("edge", edge), ("center", center)],
            ))
            .expect("first window");
        let next = recognized_window(
            3 * SECOND,
            18 * SECOND,
            &[("edge", edge), ("center", center + shift)],
        );
        let first = stitcher.push(next).expect("second window");
        assert_eq!(
            first.as_ref().map(|segment| segment.end_sample),
            Some(center + shift),
            "seam for 12 seconds of overlap and 40 ms jitter"
        );
    }

    #[test]
    fn one_second_overlaps_prefer_the_midpoint_within_one_timing_step() {
        let start = 14 * SECOND;
        let edge = start + SECOND / 20;
        let center = start + SECOND / 2;
        let shifted = center + SECOND / 25;
        let mut stitcher = Stitcher::recording(true);
        stitcher
            .push(recognized_window(
                0,
                15 * SECOND,
                &[("edge", edge), ("center", center)],
            ))
            .expect("first window");
        let next = recognized_window(start, 29 * SECOND, &[("edge", edge), ("center", shifted)]);
        let first = stitcher.push(next).expect("next window");
        assert_eq!(
            first.map(|segment| segment.end_sample),
            Some(shifted),
            "seam for 1 second overlap and 40 ms jitter"
        );
    }
}
