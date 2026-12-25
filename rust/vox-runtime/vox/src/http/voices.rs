//! `/v1/audio/voices`: listing, registering, deleting and downloading saved
//! voices, with a limit on concurrent voice management.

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

use super::{ApiError, App};
use crate::voices::{source_limit, Store};

const MULTIPART_OVERHEAD_BYTES: usize = 16 * 1024;
const CONCURRENT_OPERATIONS: usize = 4;

/// The voice routes. Registering, deleting and downloading a voice share a
/// limit of concurrent operations. Registration bodies are limited to the
/// smaller of the voice source limit and `upload_bytes`.
pub(super) fn routes(upload_bytes: usize) -> Router<App> {
    let body_bytes = source_limit(upload_bytes) + MULTIPART_OVERHEAD_BYTES;
    let operations = Arc::new(Semaphore::new(CONCURRENT_OPERATIONS));
    Router::new()
        .route(
            "/v1/audio/voices",
            get(listing::list).merge(
                post(registration::create)
                    .layer(DefaultBodyLimit::max(body_bytes))
                    .layer(middleware::from_fn_with_state(operations.clone(), limit)),
            ),
        )
        .route(
            "/v1/audio/voices/{id}",
            delete(saved_voice::remove)
                .layer(middleware::from_fn_with_state(operations.clone(), limit)),
        )
        .route(
            "/v1/audio/voices/{id}/reference",
            get(saved_voice::reference).layer(middleware::from_fn_with_state(operations, limit)),
        )
}

async fn limit(
    State(operations): State<Arc<Semaphore>>,
    request: Request,
    next: Next,
) -> Result<Response, ApiError> {
    let _operation = operations.try_acquire().map_err(|_| {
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
