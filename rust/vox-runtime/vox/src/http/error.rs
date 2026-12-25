//! The HTTP error response, `{"detail": ...}` with its status, and how
//! engine, model and voice errors map onto it.

use std::borrow::Cow;

use axum::{
    http::{header, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde::Serialize;

use crate::{models::SelectionError, speech, voices};

/// A failed request: its status and the `detail` message sent to clients.
#[derive(Debug)]
pub(super) struct ApiError {
    /// The response status.
    pub(super) status: StatusCode,
    message: Cow<'static, str>,
}

impl ApiError {
    /// An error answered with `status` and `message`.
    pub(super) fn new(status: StatusCode, message: impl Into<Cow<'static, str>>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    /// A `400 Bad Request` with `message`.
    pub(super) fn invalid(message: &'static str) -> Self {
        Self::new(StatusCode::BAD_REQUEST, message)
    }

    /// A `413 Payload Too Large` for a request over its byte limit.
    pub(super) fn too_large() -> Self {
        Self::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Request exceeds the configured byte limit",
        )
    }
}

impl From<speech::Error> for ApiError {
    fn from(error: speech::Error) -> Self {
        match error {
            speech::Error::Invalid(reason) => Self::invalid(reason),
            speech::Error::ModelSelection(error) => error.into(),
            speech::Error::Busy => Self::new(
                StatusCode::TOO_MANY_REQUESTS,
                "Speech capacity stayed full; retry later",
            ),
            speech::Error::Unavailable => {
                Self::new(StatusCode::SERVICE_UNAVAILABLE, "Speech engine unavailable")
            }
            speech::Error::Internal => {
                Self::new(StatusCode::INTERNAL_SERVER_ERROR, "Speech request failed")
            }
        }
    }
}

impl From<SelectionError> for ApiError {
    fn from(error: SelectionError) -> Self {
        match error {
            SelectionError::Missing => Self::new(StatusCode::NOT_FOUND, error.message()),
            SelectionError::WrongKind(_) => Self::invalid(error.message()),
        }
    }
}

impl From<voices::Error> for ApiError {
    fn from(error: voices::Error) -> Self {
        match error {
            voices::Error::Invalid(reason) => Self::invalid(reason),
            voices::Error::ModelSelection(error) => error.into(),
            voices::Error::Missing => Self::new(StatusCode::NOT_FOUND, "Unknown voice ID"),
            voices::Error::Full => Self::new(StatusCode::CONFLICT, "The voice store is full"),
            voices::Error::Busy => {
                Self::new(StatusCode::TOO_MANY_REQUESTS, "Voice storage is busy")
            }
            voices::Error::Unavailable => Self::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "Voice storage is unavailable",
            ),
        }
    }
}

#[derive(Serialize)]
struct ErrorBody {
    detail: Cow<'static, str>,
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut response = (
            self.status,
            Json(ErrorBody {
                detail: self.message,
            }),
        )
            .into_response();
        if self.status == StatusCode::UNAUTHORIZED {
            response
                .headers_mut()
                .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
        }
        response
    }
}
