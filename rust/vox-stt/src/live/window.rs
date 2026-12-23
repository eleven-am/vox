//! The speech windows and pause identities the segmenter hands to the turn.

#[cfg(feature = "turn-replay")]
use crate::turn_replay::PauseTrace;
use crate::TranscriptSegment;

use super::silence::DecodeAudio;

/// A span of speech the segmenter released for a final decode.
pub(super) struct AudioWindow {
    pub(super) start_sample: u64,
    pub(super) end_sample: u64,
    pub(super) audio: DecodeAudio,
    pub(super) pause: Option<PauseId>,
    pub(super) speech_onset: Option<u64>,
    #[cfg(feature = "turn-replay")]
    pub(super) trace: Option<PauseTrace>,
}

/// Identifies one pause scored by the turn-end model within a session.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct PauseId(pub(super) u64);

/// The pause the turn already holds a recognized transcript for.
///
/// A window retained across a long pause has no pause of its own.
#[derive(Clone, Copy)]
pub(super) struct RecognizedPause {
    pub(super) pause: Option<PauseId>,
    pub(super) end_sample: u64,
}

impl RecognizedPause {
    /// Whether this transcript covers the pause ending at `end_sample`;
    /// a retained transcript matches only when the turn has no open tail.
    pub(super) fn matches(self, pause: Option<PauseId>, end_sample: u64, retained: bool) -> bool {
        self.end_sample == end_sample && (self.pause == pause || (self.pause.is_none() && retained))
    }
}

/// A turn preview ready to publish for the pause `id`.
pub(super) struct PreviewDraft {
    pub(super) id: PauseId,
    pub(super) segment: TranscriptSegment,
}
