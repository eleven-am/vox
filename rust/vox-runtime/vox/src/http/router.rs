//! Assembly of the HTTP routes and the state their handlers share.

use std::{io, sync::Arc};

use axum::{
    extract::DefaultBodyLimit,
    http::StatusCode,
    middleware,
    routing::{get, post},
    Router,
};
use tokio::sync::Semaphore;

use super::{
    authenticate, models, narration, openapi, probes, realtime, recording_stream, synthesis,
    transcription, voices, ApiError,
};
use crate::Vox;

const MAX_UPLOAD_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const MAX_SPEECH_RESPONSES: usize = 4;

/// State shared by every HTTP handler.
#[derive(Clone)]
pub(super) struct App {
    /// The speech engines.
    pub(super) vox: Arc<Vox>,
    /// Admission and size limits for audio uploads.
    pub(super) uploads: transcription::Uploads,
    /// Admission for concurrent speech responses.
    pub(super) speech_responses: Arc<Semaphore>,
}

/// The HTTP API serving `vox`, requiring `key` on protected routes when it is
/// set and accepting uploads up to `upload_bytes`.
///
/// Fails when `upload_bytes` is zero or above 16 GiB, or when voice storage
/// is configured without an API key.
pub fn router(vox: Arc<Vox>, key: Option<String>, upload_bytes: usize) -> io::Result<Router> {
    if upload_bytes == 0 || upload_bytes as u64 > MAX_UPLOAD_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Invalid VOX_MAX_UPLOAD_BYTES",
        ));
    }
    let key = key.and_then(|key| (!key.trim().is_empty()).then(|| Arc::<str>::from(key.trim())));
    if key.is_none() && vox.tts.voice_store().is_some() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Voice storage requires a configured API key",
        ));
    }
    let app = App {
        vox,
        uploads: transcription::Uploads::new(upload_bytes),
        speech_responses: Arc::new(Semaphore::new(MAX_SPEECH_RESPONSES)),
    };
    Ok(routes(app.uploads.body_limit())
        .layer(middleware::from_fn_with_state(key.clone(), authenticate))
        .merge(voices::routes(key, app.uploads.byte_limit()))
        .merge(probes::routes())
        .fallback(route_not_found)
        .method_not_allowed_fallback(method_not_allowed)
        .with_state(app))
}

async fn route_not_found() -> ApiError {
    ApiError::new(StatusCode::NOT_FOUND, "Not Found")
}

async fn method_not_allowed() -> ApiError {
    ApiError::new(StatusCode::METHOD_NOT_ALLOWED, "Method Not Allowed")
}

fn routes(upload_body_limit: usize) -> Router<App> {
    Router::new()
        .merge(openapi::routes())
        .merge(models::routes())
        .route("/v1/audio/stream", get(realtime::upgrade))
        .route("/v1/audio/speech/stream", get(narration::upgrade))
        .route(
            "/v1/audio/transcriptions/stream",
            get(recording_stream::upgrade),
        )
        .route(
            "/v1/audio/transcriptions",
            post(transcription::transcribe).layer(DefaultBodyLimit::max(upload_body_limit)),
        )
        .route(
            "/v1/audio/speech",
            post(synthesis::synthesize).layer(DefaultBodyLimit::max(synthesis::BODY_BYTES)),
        )
}

#[cfg(test)]
mod tests {
    use axum::body::{to_bytes, Body};
    use axum::http::Request;
    use tower::Service;

    use super::*;

    #[tokio::test]
    async fn unknown_routes_and_methods_answer_with_a_json_detail() {
        let app = Router::new()
            .route("/audio", post(|| async { StatusCode::NO_CONTENT }))
            .fallback(route_not_found)
            .method_not_allowed_fallback(method_not_allowed);
        let mut service = app.into_service::<Body>();
        for (request, status, detail) in [
            (
                Request::get("/missing").body(Body::empty()).unwrap(),
                StatusCode::NOT_FOUND,
                "Not Found",
            ),
            (
                Request::get("/audio").body(Body::empty()).unwrap(),
                StatusCode::METHOD_NOT_ALLOWED,
                "Method Not Allowed",
            ),
        ] {
            let response = service.call(request).await.unwrap();
            assert_eq!(response.status(), status);
            let body = to_bytes(response.into_body(), 1024).await.unwrap();
            let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(body, serde_json::json!({ "detail": detail }));
        }
    }
}
