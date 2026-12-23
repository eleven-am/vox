//! What a live session publishes and how it decides that a turn has ended.

#[cfg(feature = "turn-replay")]
use crate::turn_replay::Trace;
use crate::{turn_endpoint::TurnEndpoint, PartialCadence};

/// The behaviour a session was opened with.
///
/// Without an `endpoint` a turn ends after a fixed silence; with one, the
/// smart-turn model decides.
#[derive(Default)]
pub(super) struct LiveMode {
    pub(super) endpoint: Option<TurnEndpoint>,
    pub(super) conversation_events: bool,
    pub(super) turn_previews: bool,
    pub(super) capture_context: bool,
    pub(super) word_timestamps: bool,
    pub(super) partials: Option<PartialCadence>,
    #[cfg(feature = "turn-replay")]
    pub(super) collect: bool,
    #[cfg(feature = "turn-replay")]
    pub(super) trace: Option<Trace>,
}

impl LiveMode {
    /// Whether turns are only observed for replay collection and never released.
    pub(super) fn collecting(&self) -> bool {
        #[cfg(feature = "turn-replay")]
        {
            self.collect
        }
        #[cfg(not(feature = "turn-replay"))]
        {
            false
        }
    }

    /// Whether speech onsets and stops are tracked.
    pub(super) fn detect_boundaries(&self) -> bool {
        #[cfg(feature = "turn-replay")]
        if self.trace.is_some() {
            return true;
        }
        self.conversation_events
    }
}
