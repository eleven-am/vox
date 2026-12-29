//! A recording's transcript: accumulating its segments within the response
//! limit, and its plain JSON form.

use super::{Error, Transcript};
use crate::speech_context;

const MAX_TRANSCRIPT_BYTES: usize = 16 * 1024 * 1024;
const MAX_TRANSCRIPT_SEGMENTS: usize = 16_384;
const TIMED_WORD_BUDGET_BYTES: usize = 96;

/// A recording's full transcript.
pub(crate) struct DetailedTranscript {
    /// The transcript text.
    pub text: String,
    /// The language the client declared.
    pub language: Option<String>,
    /// The recording's length in 16 kHz samples.
    pub duration_samples: u64,
    /// Milliseconds spent transcribing.
    pub processing_ms: i32,
    /// Whether token durations were missing during recognition.
    pub missing_word_durations: bool,
    /// The recognized segments, when kept.
    pub segments: Vec<vox_stt::TranscriptSegment>,
    /// The speech context, when it was requested.
    pub speech_context: Option<speech_context::Context>,
}

impl DetailedTranscript {
    /// Takes the speech context out as JSON.
    pub(crate) fn take_speech_context_json(&mut self) -> Option<serde_json::Value> {
        self.speech_context
            .take()
            .map(|context| crate::grpc::struct_json(context.into_wire()))
    }

    /// The plain JSON transcript.
    pub(crate) fn into_plain_json(mut self) -> Transcript {
        let speech_context = self.take_speech_context_json();
        Transcript {
            text: self.text,
            speech_context,
        }
    }
}

/// The text and segments of a transcript as recognition produces them,
/// bounded by the response limit.
pub(crate) struct TranscriptParts {
    include_segments: bool,
    word_timestamps: bool,
    /// The text so far, segments joined by spaces.
    pub(crate) text: String,
    /// The kept segments.
    pub(crate) segments: Vec<vox_stt::TranscriptSegment>,
    words: usize,
    exceeded: bool,
}

impl TranscriptParts {
    /// Empty parts that keep segments when `include_segments` or
    /// `word_timestamps` asks for them.
    pub(crate) fn new(include_segments: bool, word_timestamps: bool) -> Self {
        Self {
            include_segments: include_segments || word_timestamps,
            word_timestamps,
            text: String::new(),
            segments: Vec::new(),
            words: 0,
            exceeded: false,
        }
    }

    /// Adds a nonblank segment. Fails with [`vox_stt::Error::Cancelled`],
    /// stopping recognition, once the response would exceed its limit.
    pub(crate) fn push(&mut self, segment: vox_stt::TranscriptSegment) -> vox_stt::Result<()> {
        let part = segment.text.trim();
        if part.is_empty() {
            return Ok(());
        }
        self.words = self.words.saturating_add(segment.words.len());
        let text_copies = 1 + self.include_segments as usize + self.word_timestamps as usize;
        let text_bytes = (self.text.len() + part.len() + 1).saturating_mul(text_copies);
        let estimate = self
            .words
            .saturating_mul(TIMED_WORD_BUDGET_BYTES)
            .saturating_add(text_bytes);
        if estimate > MAX_TRANSCRIPT_BYTES
            || (self.include_segments && self.segments.len() >= MAX_TRANSCRIPT_SEGMENTS)
        {
            self.exceeded = true;
            return Err(vox_stt::Error::Cancelled);
        }
        if !self.text.is_empty() {
            self.text.push(' ');
        }
        self.text.push_str(part);
        if self.include_segments {
            self.segments.push(segment);
        }
        Ok(())
    }

    /// The recognition `result`, reporting a transcript over the response
    /// limit as invalid rather than as the cancellation it caused.
    pub(crate) fn check<T>(&self, result: vox_stt::Result<T>) -> Result<T, Error> {
        if self.exceeded {
            return Err(Error::Invalid("Transcription exceeds the response limit"));
        }
        result.map_err(Error::from)
    }
}

/// The time of 16 kHz sample `samples` in whole milliseconds, saturating.
pub(crate) fn sample_milliseconds(samples: u64) -> i32 {
    i32::try_from(samples.saturating_mul(1000) / u64::from(vox_stt::SAMPLE_RATE))
        .unwrap_or(i32::MAX)
}
