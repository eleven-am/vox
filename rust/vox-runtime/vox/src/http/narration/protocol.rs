//! The narration stream's messages: the client's configuration and
//! commands, and the events and audio frames sent back.

use std::borrow::Cow;

use axum::body::Bytes;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::speech::Error;

/// A message the narration client sends.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum Command {
    /// Opens the stream with its voice and output settings.
    Config(Config),
    /// Appends text to narrate.
    Text {
        /// The text to append.
        text: String,
    },
    /// Ends the text input and starts narration.
    End,
}

/// The `type` of a command this stream does not accept.
#[derive(Deserialize)]
pub(super) struct CommandType {
    /// The command's `type` field.
    #[serde(rename = "type")]
    pub(super) name: String,
}

/// The stream configuration a client sends first.
#[derive(Default, Deserialize)]
#[serde(default)]
pub(super) struct Config {
    /// Requested speech model; empty selects the default.
    pub(super) model: Option<String>,
    /// Requested voice; empty selects the model's default.
    pub(super) voice: Option<String>,
    /// Requested speaking speed.
    pub(super) speed: Option<f32>,
    /// Requested language.
    pub(super) language: Option<String>,
    /// Requested audio encoding.
    pub(super) response_format: Option<String>,
    /// Requested narration chunk length in characters.
    pub(super) chunk_chars: Option<ChunkChars>,
    /// Model-specific generation parameters.
    pub(super) params: Option<serde_json::Map<String, serde_json::Value>>,
}

/// A chunk length given as a JSON number or a numeric string.
#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum ChunkChars {
    Number(i64),
    Text(String),
}

impl ChunkChars {
    /// The chunk length, with negative values as zero; `None` for an empty
    /// string. Fails for a string that is not an integer.
    pub(super) fn count(self) -> Result<Option<usize>, Error> {
        let value = match self {
            Self::Number(value) => value,
            Self::Text(value) if value.is_empty() => return Ok(None),
            Self::Text(value) => value
                .trim()
                .parse::<i64>()
                .map_err(|_| Error::Invalid("chunk_chars must be a non-negative integer"))?,
        };
        Ok(Some(usize::try_from(value.max(0)).unwrap_or(usize::MAX)))
    }
}

/// The audio encoding sent to the client.
#[derive(Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(super) enum Format {
    /// Raw 16-bit little-endian PCM.
    Pcm16,
    /// Unframed 20 ms Opus packets.
    Opus,
    /// An MP3 stream.
    Mp3,
}

impl Format {
    /// Parses a `response_format`; unset means PCM16. Fails for an
    /// unsupported name.
    pub(super) fn parse(value: Option<&str>) -> Result<Self, Error> {
        match value.unwrap_or_default().to_ascii_lowercase().as_str() {
            "" | "pcm16" => Ok(Self::Pcm16),
            "opus" => Ok(Self::Opus),
            "mp3" => Ok(Self::Mp3),
            _ => Err(Error::Invalid(
                "Unsupported response_format; expected pcm16, opus, or mp3",
            )),
        }
    }
}

/// A server event sent to the client as JSON.
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum Event {
    /// The stream accepted its configuration.
    Ready {
        /// The resolved speech model.
        model: String,
        /// The voice the client requested.
        voice: Option<String>,
        /// The audio encoding.
        response_format: Format,
        /// The narration chunk length in characters.
        chunk_chars: usize,
    },
    /// The first audio follows.
    AudioStart {
        /// Output sample rate in hertz.
        sample_rate: u32,
        /// The audio encoding.
        response_format: Format,
    },
    /// A narration chunk finished.
    Progress {
        /// Characters narrated so far.
        completed_chars: usize,
        /// Characters to narrate in all.
        total_chars: usize,
        /// Chunks narrated so far.
        chunks_completed: usize,
        /// Chunks to narrate in all.
        chunks_total: usize,
    },
    /// Narration finished.
    Done {
        /// The audio encoding.
        response_format: Format,
        /// Length of the narrated audio.
        audio_duration_ms: u64,
        /// Time spent narrating.
        processing_ms: u64,
        /// Characters narrated.
        text_length: usize,
    },
    /// A failure, recoverable or final.
    Error {
        /// What went wrong.
        message: Cow<'static, str>,
    },
}

/// One message for the client: a JSON event or a binary audio frame.
pub(super) enum Frame {
    /// A JSON event.
    Event(Event),
    /// Encoded audio.
    Audio(Bytes),
}

/// Queues `frame` for the client. Fails when the socket side has gone.
pub(super) async fn emit(frames: &mpsc::Sender<Frame>, frame: Frame) -> Result<(), Error> {
    frames.send(frame).await.map_err(|_| Error::Unavailable)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ready_echoes_requested_voice_and_wire_codec() {
        let Command::Config(config) =
            serde_json::from_str(r#"{"type":"config","response_format":"Opus","chunk_chars":0}"#)
                .unwrap()
        else {
            panic!("expected config");
        };
        assert_eq!(config.chunk_chars.unwrap().count().unwrap(), Some(0));
        assert_eq!(ChunkChars::Text("28".into()).count().unwrap(), Some(28));
        assert!(ChunkChars::Text("invalid".into()).count().is_err());
        let ready = serde_json::to_value(Event::Ready {
            model: "kokoro-tts:v1.0".into(),
            voice: config.voice,
            response_format: Format::parse(config.response_format.as_deref()).unwrap(),
            chunk_chars: 0,
        })
        .unwrap();
        assert_eq!(
            ready,
            serde_json::json!({"type":"ready","model":"kokoro-tts:v1.0","voice":null,"response_format":"opus","chunk_chars":0})
        );
    }
}
