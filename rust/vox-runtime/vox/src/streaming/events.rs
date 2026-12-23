//! The JSON events of a live stream.

use serde::Serialize;

use crate::{
    annotation::Entity,
    speech::timestamps::{Segment, Word},
};

/// One event of a live stream, tagged by `type`.
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum Event {
    /// The stream is configured and accepts audio.
    Ready,
    /// Speech began at `timestamp_ms` of stream audio.
    SpeechStarted { timestamp_ms: u32 },
    /// Speech ended at `timestamp_ms` of stream audio.
    SpeechStopped { timestamp_ms: u32 },
    /// A partial or final transcript.
    Transcript(Transcript),
    /// A failure the client can see; the stream may continue.
    Error { message: &'static str },
    /// The stream ended after its last transcript.
    Done,
}

/// A partial or final transcript of one utterance; times are relative to the
/// stream for finals and to the utterance for partials.
#[derive(Serialize)]
pub(crate) struct Transcript {
    pub text: String,
    pub is_partial: bool,
    pub start_ms: u32,
    pub end_ms: u32,
    pub audio_duration_ms: u32,
    pub processing_duration_ms: u32,
    pub model: &'static str,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub words: Vec<Word>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub segments: Vec<StreamSegment>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub entities: Vec<Entity>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub topics: Vec<String>,
    #[serde(
        serialize_with = "serialize_context",
        skip_serializing_if = "Option::is_none"
    )]
    pub speech_context: Option<prost_types::Struct>,
}

/// One timed segment of a streamed transcript.
#[derive(Serialize)]
pub(crate) struct StreamSegment {
    #[serde(flatten)]
    pub timing: Segment,
    language: Option<String>,
    confidence: Option<f32>,
}

impl StreamSegment {
    pub(super) fn new(timing: Segment, language: Option<&str>) -> Self {
        Self {
            timing,
            language: language.map(str::to_owned),
            confidence: None,
        }
    }
}

fn serialize_context<S: serde::Serializer>(
    context: &Option<prost_types::Struct>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    context
        .clone()
        .map(crate::grpc::struct_json)
        .serialize(serializer)
}
