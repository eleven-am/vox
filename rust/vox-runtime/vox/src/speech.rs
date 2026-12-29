//! Speech requests every transport shares: recognizing recordings,
//! synthesizing speech, the metadata attached to live transcripts, and the
//! errors they report.

use serde::Serialize;

pub(crate) mod encoder;
mod error;
mod generation;
mod metadata;
pub(crate) mod pcm;
mod recognition;
/// Segment and word timings.
pub(crate) mod timestamps;
mod transcript;

pub(crate) use error::Error;
pub(crate) use generation::{synthesis_speed, SpeechRequest};
pub(crate) use metadata::{LiveMetadata, LIVE_METADATA_BUDGET};
pub(crate) use recognition::RecordingRequest;
pub(crate) use transcript::{sample_milliseconds, DetailedTranscript, TranscriptParts};

/// The Parakeet model name every transcript reports.
pub(crate) const PARAKEET_MODEL: &str = "parakeet-stt:tdt-0.6b-v3";

/// The plain JSON transcript: its text and, when requested, speech context.
#[derive(Serialize)]
pub(crate) struct Transcript {
    /// The transcript text.
    pub text: String,
    /// The speech context, when it was requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speech_context: Option<serde_json::Value>,
}
