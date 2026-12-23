//! Choosing where two overlapping windows hand over to each other.

use std::ops::Range;

use super::{Window, Word, ANCHOR_TOLERANCE};

/// Where the previous window's text ends, where the next window's begins,
/// and the sample they meet at.
pub(super) struct Seam {
    pub(super) previous_until: usize,
    pub(super) next_from: usize,
    pub(super) position: u64,
}

/// Seams at a word both windows recognized in the overlap, else at its midpoint.
pub(super) fn choose_seam(
    previous: &Window,
    next: &Window,
    left: &[Word<'_>],
    right: &[Word<'_>],
) -> Seam {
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
