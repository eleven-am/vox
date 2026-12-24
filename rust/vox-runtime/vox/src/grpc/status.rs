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
        voices::Error::Full | voices::Error::Busy => {
            Status::resource_exhausted("Voice storage capacity is full")
        }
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
