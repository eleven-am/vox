//! What a request may select: the kinds of model and why a selection fails.

use serde::Serialize;

/// Whether a model recognizes or synthesizes speech.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Kind {
    /// Speech recognition.
    Stt,
    /// Speech synthesis.
    Tts,
}

impl Kind {
    /// The kind's wire name, `stt` or `tts`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stt => "stt",
            Self::Tts => "tts",
        }
    }
}

/// Why a requested model cannot be used.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SelectionError {
    /// No bundled model has that name.
    Missing,
    /// The model is not of the requested kind.
    WrongKind(Kind),
}

impl SelectionError {
    /// The client-facing message for this error.
    pub fn message(self) -> &'static str {
        match self {
            Self::Missing => "Model is not installed",
            Self::WrongKind(Kind::Stt) => "Requested model is not an STT model",
            Self::WrongKind(Kind::Tts) => "Requested model is not a TTS model",
        }
    }
}
