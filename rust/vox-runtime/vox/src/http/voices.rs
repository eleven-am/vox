//! `/v1/audio/voices`: listing, registering, deleting and downloading saved
//! voices, with the access rules voice management needs.

mod listing;
mod registration;
mod saved_voice;

use std::sync::Arc;

use axum::{
    extract::{DefaultBodyLimit, Request, State},
    http::StatusCode,
    middleware::{self, Next},
    response::Response,
    routing::{delete, get, post},
    Router,
};
use tokio::sync::Semaphore;

use super::{authenticate, check_key, ApiError, App};
use crate::voices::{Store, MAX_SOURCE_BYTES};

const MULTIPART_OVERHEAD_BYTES: usize = 16 * 1024;
const CONCURRENT_OPERATIONS: usize = 4;

#[derive(Clone)]
struct Access {
    key: Option<Arc<str>>,
    operations: Arc<Semaphore>,
}

/// The voice routes. Listing needs `key` like other API routes; changing or
/// downloading a voice always needs a configured key and a free operation
/// slot. Registration bodies are limited to the smaller of the voice source
/// limit and `upload_bytes`.
pub(super) fn routes(key: Option<Arc<str>>, upload_bytes: usize) -> Router<App> {
    let body_bytes = MAX_SOURCE_BYTES.min(upload_bytes) + MULTIPART_OVERHEAD_BYTES;
    let access = Access {
        key,
        operations: Arc::new(Semaphore::new(CONCURRENT_OPERATIONS)),
    };
    Router::new()
        .route(
            "/v1/audio/voices",
            get(listing::list)
                .layer(middleware::from_fn_with_state(
                    access.key.clone(),
                    authenticate,
                ))
                .merge(
                    post(registration::create)
                        .layer(DefaultBodyLimit::max(body_bytes))
                        .layer(middleware::from_fn_with_state(access.clone(), authorize)),
                ),
        )
        .route(
            "/v1/audio/voices/{id}",
            delete(saved_voice::remove)
                .layer(middleware::from_fn_with_state(access.clone(), authorize)),
        )
        .route(
            "/v1/audio/voices/{id}/reference",
            get(saved_voice::reference).layer(middleware::from_fn_with_state(access, authorize)),
        )
}

async fn authorize(
    State(access): State<Access>,
    request: Request,
    next: Next,
) -> Result<Response, ApiError> {
    let key = crate::auth::voice_access_key(access.key.as_deref())
        .map_err(|message| ApiError::new(StatusCode::SERVICE_UNAVAILABLE, message))?;
    check_key(Some(key), &request)?;
    let _operation = access.operations.try_acquire().map_err(|_| {
        ApiError::new(
            StatusCode::TOO_MANY_REQUESTS,
            "Voice management capacity is full",
        )
    })?;
    Ok(next.run(request).await)
}

/// The configured voice store; `503 Service Unavailable` without one.
fn store(app: &App) -> Result<&Store, ApiError> {
    app.vox.tts.voice_store().ok_or_else(|| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "Voice storage is not configured",
        )
    })
}
