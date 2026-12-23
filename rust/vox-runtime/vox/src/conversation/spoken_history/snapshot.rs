//! A reply's playout history frozen when the reply ends.

use crate::{conversation::response::Identity, grpc::wire::ConversationResponseSpokenText};

use super::Partial;

/// What was played of a reply: its completed spans and the partial tail.
pub(crate) struct Snapshot {
    pub(super) completed: String,
    pub(super) tail: Tail,
}

/// The span that was playing when the reply ended.
pub(super) enum Tail {
    /// No span was playing.
    None,
    /// Its audio was played but cannot be matched to its text.
    Omitted { played_ms: u32 },
    /// Its played audio was captured for matching against its text.
    Captured {
        text: String,
        samples: Vec<i16>,
        rate: u32,
        played_ms: u32,
    },
}

impl Snapshot {
    /// The text of every span that finished playing.
    #[cfg(test)]
    pub(crate) fn completed_text(&self) -> &str {
        &self.completed
    }

    /// The spoken-text event for reply `id`, and the partial tail still to
    /// be matched against what was played.
    pub(super) fn into_resolution(
        self,
        id: Identity,
    ) -> (ConversationResponseSpokenText, Option<Partial>) {
        let (partial_status, played_audio_ms, partial) = match self.tail {
            Tail::None => ("not_needed", 0, None),
            Tail::Omitted { played_ms } => ("partial_omitted", played_ms, None),
            Tail::Captured {
                text,
                samples,
                rate,
                played_ms,
            } => (
                "partial_omitted",
                played_ms,
                Some(Partial {
                    text,
                    samples,
                    rate,
                }),
            ),
        };
        (
            ConversationResponseSpokenText {
                response_id: id.response,
                generation_id: id.generation,
                spoken_text: self.completed,
                partial_status: partial_status.into(),
                played_audio_ms,
            },
            partial,
        )
    }
}
