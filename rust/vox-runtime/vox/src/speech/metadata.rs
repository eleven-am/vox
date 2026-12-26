//! Speech context attached to live transcripts.

use std::time::Duration;

use crate::speech_context;

/// How long a live transcript waits for speech context.
pub(crate) const LIVE_METADATA_BUDGET: Duration = Duration::from_millis(750);

/// The speech context of one live transcript.
#[derive(Default)]
pub(crate) struct LiveMetadata {
    /// The speech context, when it was requested.
    pub context: Option<prost_types::Struct>,
}

impl LiveMetadata {
    /// Reports failed speech context when analysis was requested but unavailable.
    pub(crate) fn unavailable(capture_context: bool) -> Self {
        Self {
            context: capture_context.then(|| speech_context::Context::failed().into_wire()),
        }
    }

    /// Waits for speech context subject to the deadline of the submitted analysis.
    pub(crate) async fn resolve(
        mut pending: Option<speech_context::Pending>,
        capture_context: bool,
    ) -> Self {
        match pending.as_mut() {
            Some(pending) => Self {
                context: Some(
                    speech_context::Pending::ready(Some(pending))
                        .await
                        .into_wire(),
                ),
            },
            None => Self::unavailable(capture_context),
        }
    }
}
