//! An utterance longer than one decode window, stitched from the windows
//! recognized at its long pauses.

use crate::live::decoded::RecognizedWindow;
use crate::{
    stitch::{Stitcher, Window},
    Result, TranscriptSegment,
};

/// The windows stitched so far and the sample their audio reaches.
pub(super) struct StitchedTurn {
    stitcher: Stitcher,
    end_sample: u64,
}

impl StitchedTurn {
    /// An empty stitched utterance whose first window starts at
    /// `start_sample`.
    pub(super) fn new(start_sample: u64, word_timestamps: bool) -> Self {
        Self {
            stitcher: Stitcher::starting_at(start_sample).with_word_timestamps(word_timestamps),
            end_sample: start_sample,
        }
    }

    /// The sample just past the last stitched window.
    pub(super) fn end_sample(&self) -> u64 {
        self.end_sample
    }

    /// Whether `window` starts at or after this utterance's end, so it shares
    /// no audio with it and cannot be stitched on.
    pub(super) fn ends_before(&self, window: &RecognizedWindow) -> bool {
        window.start_sample >= self.end_sample
    }

    /// Stitches `window` on and returns the text it settles, if any.
    pub(super) fn push(&mut self, window: RecognizedWindow) -> Result<Option<TranscriptSegment>> {
        self.end_sample = window.end_sample;
        self.stitcher.push(Window::from_recognition(
            window.recognition,
            window.start_sample,
            window.end_sample,
        ))
    }

    /// The text not yet settled by [`StitchedTurn::push`].
    pub(super) fn finish(self) -> Result<Option<TranscriptSegment>> {
        self.stitcher.finish()
    }
}
