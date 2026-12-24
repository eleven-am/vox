//! Handlers for one saved voice: deleting it and downloading its reference
//! audio.

use axum::{
    extract::{Path, State},
    http::{header, HeaderValue},
    response::{IntoResponse, Response},
    Json,
};
use serde::Serialize;

use super::store;
use crate::http::{ApiError, App};

/// The answer to a deletion: the voice ID and `deleted: true`.
#[derive(Serialize)]
pub(super) struct DeletedVoice {
    id: String,
    deleted: bool,
}

/// Deletes the voice `id`.
pub(super) async fn remove(
    State(app): State<App>,
    Path(id): Path<String>,
) -> Result<Json<DeletedVoice>, ApiError> {
    store(&app)?.delete(&id).await?;
    Ok(Json(DeletedVoice { id, deleted: true }))
}

/// The reference WAV of voice `id` as an uncached `<id>.wav` attachment.
pub(super) async fn reference(
    State(app): State<App>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    let wav = store(&app)?.reference_wav(&id).await?;
    let attachment = HeaderValue::from_str(&format!("attachment; filename=\"{id}.wav\""))
        .map_err(|_| ApiError::invalid("Invalid voice ID"))?;
    Ok((
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("audio/wav")),
            (header::CONTENT_DISPOSITION, attachment),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-store")),
        ],
        wav,
    )
        .into_response())
}
