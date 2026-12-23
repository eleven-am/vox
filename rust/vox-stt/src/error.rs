//! The crate's error type.

use std::{fmt, io};

use vox_runtime::GpuError;

/// Why a speech-recognition operation failed.
#[derive(Debug)]
pub enum Error {
    /// The service configuration or a session option is out of range.
    Configuration(&'static str),
    /// The service is at capacity for this kind of work.
    Busy,
    /// The service or session has shut down.
    Closed,
    /// The consumer of the session's output went away.
    Cancelled,
    /// The submitted audio is malformed or exceeds a limit.
    InvalidAudio(&'static str),
    /// The engine refused this window's audio; the worker keeps serving.
    ///
    /// Carries the worker's rejection reason unchanged.
    Rejected(String),
    /// ffmpeg could not decode the recording.
    RecordingDecode(io::Error),
    /// A file, process or runtime resource failed.
    Resource(io::Error),
    /// The recognition worker stopped mid-request and is being restarted.
    WorkerInterrupted(String),
    /// A model failed to load or run.
    Model(String),
}

impl Error {
    /// Whether this decode failure is confined to the utterance being decoded.
    ///
    /// A worker that was interrupted and is restarting, or that rejected one
    /// window, leaves the live session usable: the utterance is discarded and
    /// the next one is decoded normally.
    pub(crate) fn is_utterance_scoped(&self) -> bool {
        matches!(self, Self::WorkerInterrupted(_) | Self::Rejected(_))
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Configuration(reason) => write!(formatter, "Invalid STT configuration: {reason}"),
            Self::Busy => formatter.write_str("STT is at capacity"),
            Self::Closed => formatter.write_str("STT service or session is closed"),
            Self::Cancelled => formatter.write_str("STT output consumer closed"),
            Self::InvalidAudio(reason) => write!(formatter, "Invalid audio: {reason}"),
            Self::Rejected(reason) => write!(formatter, "STT engine rejected the audio: {reason}"),
            Self::RecordingDecode(error) => write!(formatter, "Recording decoder failed: {error}"),
            Self::Resource(error) => write!(formatter, "STT resource error: {error}"),
            Self::WorkerInterrupted(reason) => {
                write!(formatter, "STT worker interrupted: {reason}")
            }
            Self::Model(reason) => write!(formatter, "STT model error: {reason}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::RecordingDecode(error) | Self::Resource(error) => Some(error),
            _ => None,
        }
    }
}

/// A result whose error is [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

impl From<GpuError> for Error {
    fn from(error: GpuError) -> Self {
        match error {
            GpuError::Busy => Self::Busy,
            GpuError::Closed => Self::Closed,
        }
    }
}
