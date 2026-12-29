//! The failure of a speech request, mapped from recognition and synthesis
//! engine errors.

use crate::models::SelectionError;

/// Why a speech request failed, in the terms every transport reports.
#[derive(Debug)]
pub(crate) enum Error {
    /// The request is invalid, for the given reason.
    Invalid(&'static str),
    /// The requested model is missing or of the wrong kind.
    ModelSelection(SelectionError),
    /// The engine has no capacity for another request.
    Busy,
    /// The engine is not running.
    Unavailable,
    /// The request failed inside the server.
    Internal,
}

impl Error {
    /// The client-facing message for this error.
    pub fn message(&self) -> &'static str {
        match self {
            Self::Invalid(reason) => reason,
            Self::ModelSelection(error) => error.message(),
            Self::Busy => "Speech capacity is full",
            Self::Unavailable => "Speech engine unavailable",
            Self::Internal => "Speech request failed",
        }
    }
}

impl From<vox_stt::Error> for Error {
    fn from(error: vox_stt::Error) -> Self {
        match error {
            vox_stt::Error::InvalidAudio(reason) => Self::Invalid(reason),
            vox_stt::Error::Rejected(_) => {
                Self::Invalid("The speech engine could not decode this audio")
            }
            vox_stt::Error::RecordingDecode(error)
                if error.kind() == std::io::ErrorKind::InvalidData =>
            {
                Self::Invalid("Unable to decode the uploaded audio")
            }
            vox_stt::Error::Busy => Self::Busy,
            vox_stt::Error::Closed
            | vox_stt::Error::Model(_)
            | vox_stt::Error::WorkerInterrupted(_) => Self::Unavailable,
            _ => Self::Internal,
        }
    }
}

impl From<vox_tts::Error> for Error {
    fn from(error: vox_tts::Error) -> Self {
        match error {
            vox_tts::Error::Invalid(reason) | vox_tts::Error::Unsupported(reason) => {
                Self::Invalid(reason)
            }
            vox_tts::Error::Rejected(_) => {
                Self::Invalid("The speech engine could not render this text")
            }
            vox_tts::Error::Busy => Self::Busy,
            vox_tts::Error::Closed
            | vox_tts::Error::WorkerInterrupted(_)
            | vox_tts::Error::WorkerUnavailable(_)
            | vox_tts::Error::Model(_) => Self::Unavailable,
            vox_tts::Error::Cancelled => Self::Internal,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(_: std::io::Error) -> Self {
        Self::Internal
    }
}
