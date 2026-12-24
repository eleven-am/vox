//! The analysis frames of the sound track: 0.96 s long, advancing 0.48 s.

use std::ops::Range;

use crate::speech_context::sample_time::SAMPLE_RATE;

pub(super) const FRAME_SAMPLES: usize = SAMPLE_RATE * 96 / 100;
const HOP_SAMPLES: usize = SAMPLE_RATE * 48 / 100;

/// The sample ranges of each frame over `length` samples: one every hop for
/// as long as a whole frame fits. Audio shorter than a frame gives one frame,
/// reaching past the end, and no samples give none.
pub(super) fn frame_ranges(length: usize) -> Vec<Range<usize>> {
    if length == 0 {
        return Vec::new();
    }
    let frames = if length < FRAME_SAMPLES {
        1
    } else {
        (length - FRAME_SAMPLES) / HOP_SAMPLES + 1
    };
    (0..frames)
        .map(|frame| frame * HOP_SAMPLES..frame * HOP_SAMPLES + FRAME_SAMPLES)
        .collect()
}
