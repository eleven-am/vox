//! Assembly of the HTTP routes and the state their handlers share.

use std::{io, sync::Arc};

use axum::{
    extract::DefaultBodyLimit,
    http::StatusCode,
    routing::{get, post},
    Router,
};
use tokio::sync::Semaphore;

use super::{
    guard, models, narration, openapi, probes, realtime, recording_stream, synthesis,
    transcription, voices, ApiError,
};
use crate::{access::Access, Vox};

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
    /// Who may call, and whether ISIS keys are loaded.
    pub(super) access: Access,
}

/// The HTTP API serving `vox`, admitting each request through `access` and
/// accepting uploads up to `upload_bytes`. Health probes and the socket
/// route, which redeems its own ticket, are the only routes open to callers
/// without a scope.
///
/// Fails when `upload_bytes` is zero or above 16 GiB, or when voice storage
/// is configured without ISIS. `vox serve` reads its limit with
/// [`parse_upload_limit`] and checks voice storage before any listener
/// binds; the checks here guard library callers.
pub fn router(vox: Arc<Vox>, access: Access, upload_bytes: usize) -> io::Result<Router> {
    check_upload_limit(upload_bytes)?;
    if vox.tts.voice_store().is_some() {
        access
            .check_voice_storage()
            .map_err(|reason| io::Error::new(io::ErrorKind::InvalidInput, reason))?;
    }
    let app = App {
        vox,
        uploads: transcription::Uploads::new(upload_bytes),
        speech_responses: Arc::new(Semaphore::new(MAX_SPEECH_RESPONSES)),
        access: access.clone(),
    };
    Ok(guard(all_routes(&app.uploads), access)
        .fallback(route_not_found)
        .method_not_allowed_fallback(method_not_allowed)
        .with_state(app))
}

/// Reads the upload limit in bytes from its `VOX_MAX_UPLOAD_BYTES` text.
/// Fails unless it is a whole number above zero and at most 16 GiB.
pub fn parse_upload_limit(text: &str) -> io::Result<usize> {
    let upload_bytes = text.parse().map_err(|_| invalid_upload_limit())?;
    check_upload_limit(upload_bytes)?;
    Ok(upload_bytes)
}

fn check_upload_limit(upload_bytes: usize) -> io::Result<()> {
    if upload_bytes == 0 || upload_bytes as u64 > MAX_UPLOAD_BYTES {
        return Err(invalid_upload_limit());
    }
    Ok(())
}

fn invalid_upload_limit() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, "Invalid VOX_MAX_UPLOAD_BYTES")
}

async fn route_not_found() -> ApiError {
    ApiError::new(StatusCode::NOT_FOUND, "Not Found")
}

async fn method_not_allowed() -> ApiError {
    ApiError::new(StatusCode::METHOD_NOT_ALLOWED, "Method Not Allowed")
}

fn all_routes(uploads: &transcription::Uploads) -> Router<App> {
    routes(uploads.body_limit())
        .merge(voices::routes(uploads.byte_limit()))
        .merge(probes::routes())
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

    use std::collections::BTreeSet;

    use super::*;
    use crate::access::{testing::declared_routes, HTTP_ROUTES};

    #[test]
    fn every_declared_route_has_an_access_rule_and_the_table_lists_nothing_else() {
        let declared = declared_routes(&all_routes(&transcription::Uploads::new(1024)));
        let listed: BTreeSet<(String, String)> = HTTP_ROUTES
            .iter()
            .map(|(method, path, _)| ((*method).to_owned(), (*path).to_owned()))
            .collect();
        assert!(
            declared.is_subset(&listed),
            "{:?}",
            declared.difference(&listed)
        );
        let socket_routes = BTreeSet::from([
            ("POST".to_owned(), "/v1/rtc/sessions".to_owned()),
            ("GET".to_owned(), "/v1/socket".to_owned()),
        ]);
        assert_eq!(
            listed
                .difference(&declared)
                .cloned()
                .collect::<BTreeSet<_>>(),
            socket_routes
        );
    }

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
