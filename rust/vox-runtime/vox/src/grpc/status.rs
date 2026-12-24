//! The gRPC status codes Vox's domain errors are reported with.

use tonic::Status;

use crate::{conversation, models::SelectionError, speech, voices};

/// `NOT_FOUND` for an unknown model, `INVALID_ARGUMENT` for one of the
/// wrong kind.
pub(crate) fn model_selection_status(error: SelectionError) -> Status {
    match error {
        SelectionError::Missing => Status::not_found(error.message()),
        SelectionError::WrongKind(_) => Status::invalid_argument(error.message()),
    }
}

/// The status of a failed speech recognition, synthesis or annotation.
pub(super) fn speech_status(error: speech::Error) -> Status {
    match error {
        speech::Error::Invalid(reason) => Status::invalid_argument(reason),
        speech::Error::ModelSelection(error) => model_selection_status(error),
        speech::Error::Busy => Status::resource_exhausted("Speech capacity is full"),
        speech::Error::Unavailable => Status::unavailable("Speech engine unavailable"),
        speech::Error::Internal => Status::internal("Speech request failed"),
    }
}

/// The status of a failed saved-voice operation.
pub(super) fn voice_status(error: voices::Error) -> Status {
    match error {
        voices::Error::Invalid(reason) => Status::invalid_argument(reason),
        voices::Error::ModelSelection(error) => model_selection_status(error),
        voices::Error::Missing => Status::not_found("Unknown voice ID"),
        voices::Error::Full => Status::failed_precondition("The voice store is full"),
        voices::Error::Busy => Status::resource_exhausted("Voice storage is busy"),
        voices::Error::Unavailable => Status::unavailable("Voice storage is unavailable"),
    }
}

impl From<conversation::Error> for Status {
    fn from(error: conversation::Error) -> Self {
        let message = error.message();
        match error {
            conversation::Error::Invalid(_) => Status::invalid_argument(message),
            conversation::Error::NotFound(_) => Status::not_found(message),
            conversation::Error::Conflict(_) => Status::failed_precondition(message),
            conversation::Error::Busy(_) => Status::resource_exhausted(message),
            conversation::Error::Deadline(_) => Status::deadline_exceeded(message),
            conversation::Error::Closed(_) => Status::cancelled(message),
            conversation::Error::Unavailable(_) => Status::unavailable(message),
            conversation::Error::Internal(_) => Status::internal(message),
        }
    }
}

#[cfg(test)]
mod tests {
    use tonic::Code;

    use super::*;

    #[test]
    fn a_full_voice_store_is_a_failed_precondition() {
        let status = voice_status(voices::Error::Full);
        assert_eq!(status.code(), Code::FailedPrecondition);
        assert_eq!(status.message(), "The voice store is full");
    }

    #[test]
    fn a_busy_voice_store_is_retryable_resource_exhaustion() {
        let status = voice_status(voices::Error::Busy);
        assert_eq!(status.code(), Code::ResourceExhausted);
        assert_eq!(status.message(), "Voice storage is busy");
    }
}
