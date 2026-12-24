//! Segment and word timings of a transcript in milliseconds from an origin.

use serde::Serialize;

use super::sample_milliseconds;
use crate::grpc::wire;

/// A transcript segment with its timing and its words.
#[derive(Clone, Serialize)]
pub(crate) struct Segment {
    /// The segment text.
    pub text: String,
    /// Start, in milliseconds from the origin.
    pub start_ms: i32,
    /// End, in milliseconds from the origin.
    pub end_ms: i32,
    /// The timed words.
    pub words: Vec<Word>,
}

impl Segment {
    /// The segment timed relative to 16 kHz sample `origin`.
    pub fn from_samples(segment: vox_stt::TranscriptSegment, origin: u64) -> Self {
        Self {
            text: segment.text,
            start_ms: sample_milliseconds(segment.start_sample.saturating_sub(origin)),
            end_ms: sample_milliseconds(segment.end_sample.saturating_sub(origin)),
            words: segment
                .words
                .into_iter()
                .map(|word| Word::from_samples(word, origin))
                .collect(),
        }
    }

    /// The segment as a gRPC message.
    pub fn into_wire(self) -> wire::TranscriptSegment {
        wire::TranscriptSegment {
            text: self.text,
            start_ms: self.start_ms,
            end_ms: self.end_ms,
            words: self.words.into_iter().map(Word::into_wire).collect(),
        }
    }
}

/// One word with its timing.
#[derive(Clone, Serialize)]
pub(crate) struct Word {
    word: String,
    start_ms: i32,
    end_ms: i32,
    confidence: Option<f32>,
}

impl Word {
    /// The word timed relative to 16 kHz sample `origin`.
    pub fn from_samples(word: vox_stt::TranscriptWord, origin: u64) -> Self {
        Self {
            word: word.text,
            start_ms: sample_milliseconds(word.start_sample.saturating_sub(origin)),
            end_ms: sample_milliseconds(word.end_sample.saturating_sub(origin)),
            confidence: None,
        }
    }

    /// The word as a gRPC message.
    pub fn into_wire(self) -> wire::WordTimestamp {
        wire::WordTimestamp {
            word: self.word,
            start_ms: self.start_ms,
            end_ms: self.end_ms,
            confidence: self.confidence,
        }
    }
}
