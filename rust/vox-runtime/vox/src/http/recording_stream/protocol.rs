//! The recording stream's wire messages: the client's configuration and
//! commands, and the events sent back.

use serde::{Deserialize, Serialize};
use vox_stt::{RecordingFormat, RecordingProgress, RecordingStreamFormat};

use crate::speech::{sample_milliseconds, timestamps::Segment, Error, PARAKEET_MODEL};

/// A client text frame: the opening configuration or the end of audio.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum Command {
    /// Opens the stream with its recognition settings.
    Config(Config),
    /// Marks the end of the uploaded audio.
    End,
}

/// The stream configuration a client sends first.
#[derive(Default, Deserialize)]
#[serde(default)]
pub(super) struct Config {
    /// Requested recognition model; empty selects the default.
    pub(super) model: Option<String>,
    /// Language hint passed through to the transcript.
    pub(super) language: Option<String>,
    sample_rate: Option<u32>,
    input_format: Option<String>,
    chunk_ms: Option<Number>,
    overlap_ms: Option<Number>,
    /// Requested sampling temperature, validated against the model.
    pub(super) temperature: Option<f32>,
    /// Whether word timings are returned.
    pub(super) word_timestamps: bool,
    /// Whether speech context is analyzed.
    pub(super) speech_context: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Number {
    Int(i64),
    Str(String),
}

fn bounded(value: Option<Number>, default: u32, min: u32, max: u32) -> Result<u32, Error> {
    let value = match value {
        Some(Number::Int(value)) => value,
        Some(Number::Str(text)) if !text.is_empty() => text
            .trim()
            .parse::<i64>()
            .map_err(|_| Error::Invalid("Expected integer chunk and overlap durations"))?,
        _ => return Ok(default),
    };
    Ok(value.clamp(i64::from(min), i64::from(max)) as u32)
}

/// The `ready` event: the normalized stream settings.
#[derive(Serialize)]
pub(super) struct Ready {
    model: &'static str,
    sample_rate: u32,
    input_format: String,
    /// Recognition chunk length in milliseconds.
    pub(super) chunk_ms: u32,
    /// Overlap between chunks in milliseconds.
    pub(super) overlap_ms: u32,
}

impl Config {
    /// Resolves the input format and chunking, clamping durations to their
    /// bounds. Fails for an unsupported format, a non-integer duration, or an
    /// overlap not smaller than the chunk.
    pub(super) fn normalize(&mut self) -> Result<(RecordingStreamFormat, Ready), Error> {
        let rate = self
            .sample_rate
            .filter(|rate| *rate != 0)
            .unwrap_or(vox_stt::SAMPLE_RATE);
        let name = self
            .input_format
            .take()
            .filter(|name| !name.is_empty())
            .map_or_else(|| "pcm16".into(), |name| name.to_ascii_lowercase());
        let format = match name.as_str() {
            "pcm16" => RecordingStreamFormat::Pcm16(rate),
            "wav" | "flac" | "mp3" | "ogg" | "webm" => RecordingStreamFormat::Encoded(
                RecordingFormat::from_hint(&name).ok_or(Error::Internal)?,
            ),
            _ => return Err(Error::Invalid("Unsupported transcription stream format")),
        };
        let chunk_ms = bounded(self.chunk_ms.take(), 30_000, 1_000, 120_000)?;
        let overlap_ms = bounded(self.overlap_ms.take(), 1_000, 0, 10_000)?;
        if overlap_ms >= chunk_ms {
            return Err(Error::Invalid("overlap_ms must be smaller than chunk_ms"));
        }
        Ok((
            format,
            Ready {
                model: PARAKEET_MODEL,
                sample_rate: rate,
                input_format: name,
                chunk_ms,
                overlap_ms,
            },
        ))
    }
}

/// A server event sent to the client as JSON.
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum Event {
    /// The stream accepted its configuration.
    Ready(Ready),
    /// Upload and recognition progress.
    Progress {
        /// Milliseconds of audio received.
        uploaded_ms: i32,
        /// Milliseconds of audio recognized.
        processed_ms: i32,
        /// Recognition chunks finished.
        chunks_completed: u64,
    },
    /// The final transcript.
    Done(Done),
    /// A failure, recoverable or final.
    Error {
        /// What went wrong.
        message: &'static str,
    },
}

impl From<RecordingProgress> for Event {
    fn from(progress: RecordingProgress) -> Self {
        Self::Progress {
            uploaded_ms: sample_milliseconds(progress.uploaded_samples),
            processed_ms: sample_milliseconds(progress.processed_samples),
            chunks_completed: progress.chunks_completed,
        }
    }
}

/// The `done` event: the whole recording's transcript.
#[derive(Serialize)]
pub(super) struct Done {
    /// The recognition model.
    pub(super) model: &'static str,
    /// The full transcript.
    pub(super) text: String,
    /// The detected language, when known.
    pub(super) language: Option<String>,
    /// Length of the recording in milliseconds.
    pub(super) duration_ms: i32,
    /// Time spent recognizing it, in milliseconds.
    pub(super) processing_ms: i32,
    /// The timed transcript segments.
    pub(super) segments: Vec<Segment>,
    /// The speech-context result, when it was requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) speech_context: Option<serde_json::Value>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ready_matches_python_defaults_and_explicit_overlap_rules() {
        let Command::Config(mut config) = serde_json::from_str(
            r#"{"type":"config","input_format":"WebM","chunk_ms":"1000","overlap_ms":-2}"#,
        )
        .unwrap() else {
            panic!("expected a recording config");
        };
        let (_, ready) = config.normalize().unwrap();
        assert_eq!(
            serde_json::to_value(Event::Ready(ready)).unwrap(),
            serde_json::json!({
                "type":"ready", "model":PARAKEET_MODEL, "sample_rate":16000,
                "input_format":"webm", "chunk_ms":1000, "overlap_ms":0
            })
        );
        let mut invalid = Config {
            chunk_ms: Some(Number::Int(1000)),
            ..Default::default()
        };
        assert!(invalid.normalize().is_err());
    }
}
