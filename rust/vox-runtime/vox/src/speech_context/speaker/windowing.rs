//! The analysis windows of the speaker track: 2.5 s long, advancing 1 s.

use std::ops::Range;

use crate::speech_context::sample_time::{sample_ms, SAMPLE_RATE};

const WINDOW_SAMPLES: usize = SAMPLE_RATE * 5 / 2;
const HOP_SAMPLES: usize = SAMPLE_RATE;

/// The sample ranges of each window over `length` samples: windows start every
/// hop, and the first one that reaches the end is cut short there and is the
/// last. A window whose millisecond span rounds to zero, which only a
/// recording of a few samples produces, is not emitted, so every window has a
/// duration the reducer accepts. No samples give no windows.
pub(super) fn window_ranges(length: usize) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < length {
        let end = length.min(start + WINDOW_SAMPLES);
        if sample_ms(end) > sample_ms(start) {
            ranges.push(start..end);
        }
        if end == length {
            break;
        }
        start += HOP_SAMPLES;
    }
    ranges
}
