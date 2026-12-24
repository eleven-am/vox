//! The transcription response formats and their timing options.

use axum::{
    response::{IntoResponse, Response},
    Json,
};

use super::verbose::VerboseTranscript;
use crate::{annotation::Annotation, speech::DetailedTranscript};

/// The `response_format` of a transcription.
pub(super) enum AudioFormat {
    /// `{"text": ...}`, as OpenAI returns.
    Json,
    /// The bare transcript text.
    Text,
    /// OpenAI's `verbose_json` with the requested timings.
    Verbose(TimestampGranularities),
}

impl AudioFormat {
    /// Whether the response lists segments.
    pub(super) fn includes_segments(&self) -> bool {
        matches!(self, Self::Verbose(timestamps) if timestamps.segments)
    }

    /// The response for `transcript` in this format.
    pub(super) fn respond(
        self,
        transcript: DetailedTranscript,
        annotation: Annotation,
    ) -> Response {
        match self {
            Self::Json => Json(transcript.into_plain_json()).into_response(),
            Self::Text => transcript.text.into_response(),
            Self::Verbose(timestamps) => {
                let mut transcript = transcript;
                let speech_context = transcript.take_speech_context_json();
                Json(VerboseTranscript::from_recording(
                    &transcript,
                    timestamps,
                    speech_context,
                    annotation,
                ))
                .into_response()
            }
        }
    }
}

/// The `timestamp_granularities` a verbose response includes.
#[derive(Default)]
pub(super) struct TimestampGranularities {
    /// Whether any granularity was named.
    pub(super) specified: bool,
    /// Whether segments are listed.
    pub(super) segments: bool,
    /// Whether words are listed.
    pub(super) words: bool,
}

impl TimestampGranularities {
    /// Adds a field value: a JSON array or a comma-separated list of names.
    pub(super) fn add(&mut self, value: &str) {
        let value = value.trim();
        if value.starts_with('[') {
            if let Ok(values) = serde_json::from_str::<Vec<serde_json::Value>>(value) {
                for item in &values {
                    self.add_name(item.as_str().unwrap_or("unknown"));
                }
                return;
            }
        }
        for name in value.split(',') {
            self.add_name(name);
        }
    }

    fn add_name(&mut self, name: &str) {
        let name = name.trim();
        self.specified |= !name.is_empty();
        self.segments |= name.eq_ignore_ascii_case("segment");
        self.words |= name.eq_ignore_ascii_case("word");
    }

    /// Lists segments when no granularity was named.
    pub(super) fn with_default(mut self) -> Self {
        self.segments |= !self.specified;
        self
    }
}
