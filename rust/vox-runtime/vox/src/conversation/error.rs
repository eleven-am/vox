//! The error type of conversation sessions and their RTC transport.
//!
//! Each variant names what went wrong. Transports translate it at their
//! boundary: gRPC into a `tonic::Status`, PondSocket into an HTTP status or a
//! JSON error event, and RTC signaling into an `rtc.signaling_error` code.

use std::{borrow::Cow, fmt};

use crate::models::SelectionError;

/// A conversation or RTC failure with its client-facing message.
#[derive(Debug)]
pub(crate) enum Error {
    /// The client sent a malformed or inapplicable request.
    Invalid(Cow<'static, str>),
    /// The client named a model, voice or session that does not exist.
    NotFound(Cow<'static, str>),
    /// The request does not fit the state of the session or negotiation.
    Conflict(Cow<'static, str>),
    /// A capacity, queue or identity limit was reached; a later retry may succeed.
    Busy(Cow<'static, str>),
    /// An operation did not finish within its deadline.
    Deadline(Cow<'static, str>),
    /// The client, peer or session went away.
    Closed(Cow<'static, str>),
    /// A required engine, worker or peer could not serve the request.
    Unavailable(Cow<'static, str>),
    /// The server broke one of its own invariants.
    Internal(Cow<'static, str>),
}

impl Error {
    /// The client-facing description of the failure.
    pub(crate) fn message(&self) -> &str {
        match self {
            Self::Invalid(message)
            | Self::NotFound(message)
            | Self::Conflict(message)
            | Self::Busy(message)
            | Self::Deadline(message)
            | Self::Closed(message)
            | Self::Unavailable(message)
            | Self::Internal(message) => message,
        }
    }

    /// Whether the client caused the failure and can correct it by sending a
    /// different request, rather than the server failing to serve a valid one.
    pub(crate) fn client_correctable(&self) -> bool {
        match self {
            Self::Invalid(_) | Self::NotFound(_) | Self::Conflict(_) => true,
            Self::Busy(_)
            | Self::Deadline(_)
            | Self::Closed(_)
            | Self::Unavailable(_)
            | Self::Internal(_) => false,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.message())
    }
}

impl From<SelectionError> for Error {
    fn from(error: SelectionError) -> Self {
        match error {
            SelectionError::Missing => Self::NotFound(error.message().into()),
            SelectionError::WrongKind(_) => Self::Invalid(error.message().into()),
        }
    }
}

impl From<vox_tts::Error> for Error {
    fn from(error: vox_tts::Error) -> Self {
        let message = error.to_string().into();
        match error {
            vox_tts::Error::Invalid(_)
            | vox_tts::Error::Unsupported(_)
            | vox_tts::Error::Rejected(_) => Self::Invalid(message),
            vox_tts::Error::Busy => Self::Busy(message),
            vox_tts::Error::Closed | vox_tts::Error::Cancelled => Self::Closed(message),
            vox_tts::Error::WorkerInterrupted(_)
            | vox_tts::Error::WorkerUnavailable(_)
            | vox_tts::Error::Model(_) => Self::Unavailable(message),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_client_mistakes_are_client_correctable() {
        for error in [
            Error::Invalid("profile".into()),
            Error::NotFound("model".into()),
            Error::Conflict("generation".into()),
        ] {
            assert!(error.client_correctable(), "{error}");
        }
        for error in [
            Error::Busy("busy".into()),
            Error::Deadline("late".into()),
            Error::Closed("gone".into()),
            Error::Unavailable("engine".into()),
            Error::Internal("bug".into()),
        ] {
            assert!(!error.client_correctable(), "{error}");
        }
    }

    #[test]
    fn tts_worker_and_lifecycle_failures_are_not_client_correctable() {
        for error in [
            vox_tts::Error::Closed,
            vox_tts::Error::Cancelled,
            vox_tts::Error::WorkerInterrupted("restarted".into()),
            vox_tts::Error::WorkerUnavailable("starting".into()),
            vox_tts::Error::Model("broken".into()),
            vox_tts::Error::Busy,
        ] {
            let message = error.to_string();
            let error = Error::from(error);
            assert!(!error.client_correctable(), "{message}");
            assert_eq!(error.message(), message);
        }
        for error in [
            vox_tts::Error::Invalid("voice"),
            vox_tts::Error::Unsupported("language"),
            vox_tts::Error::Rejected("text".into()),
        ] {
            assert!(Error::from(error).client_correctable());
        }
    }
}
