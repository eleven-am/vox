//! Request IDs and the access log line, as in Python Vox's
//! `RequestIdMiddleware`.
//!
//! An incoming `X-Request-ID` is kept after trimming whitespace; a missing or
//! blank one is replaced by 12 hex characters of a UUIDv4. The ID is echoed on
//! every response, recorded as the `rid` field of a `request` span around the
//! handler, and every path except the health probes logs one `INFO` line
//! `METHOD /path -> STATUS (N ms)` under the `vox.server.request` logger. A
//! request whose handler panics logs an `ERROR` line `METHOD /path failed
//! after N ms`, and a panicked or cancelled request reports status 500, as
//! Python does. Header values and query strings are never logged.

use std::{thread, time::Instant};

use axum::{
    extract::Request,
    http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode},
    middleware::Next,
    response::Response,
};
use tracing::{Instrument, Span};

/// The request ID header, accepted from callers and set on every response.
pub(super) const REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");

const QUIET_PATHS: [&str; 5] = ["/", "/health", "/healthz", "/readyz", "/v1/health"];

/// Middleware that assigns the request ID, runs the request inside its span,
/// echoes the ID on the response and logs how the request ended.
pub(super) async fn request_id(mut request: Request, next: Next) -> Response {
    let id = incoming(request.headers()).unwrap_or_else(generated);
    request.headers_mut().insert(REQUEST_ID, id.clone());
    let mut access = AccessLog {
        method: request.method().clone(),
        path: request.uri().path().to_owned(),
        span: tracing::info_span!("request", rid = %String::from_utf8_lossy(id.as_bytes())),
        started: Instant::now(),
        status: None,
    };
    let mut response = next.run(request).instrument(access.span.clone()).await;
    access.status = Some(response.status());
    response.headers_mut().insert(REQUEST_ID, id);
    response
}

/// One request's access log entry, written when the request ends: normally,
/// by a panic, or by the request future being dropped.
struct AccessLog {
    method: Method,
    path: String,
    span: Span,
    started: Instant,
    status: Option<StatusCode>,
}

impl Drop for AccessLog {
    fn drop(&mut self) {
        let Self {
            method,
            path,
            span,
            started,
            status,
        } = self;
        let elapsed = started.elapsed().as_millis();
        let status = status.unwrap_or(StatusCode::INTERNAL_SERVER_ERROR).as_u16();
        span.in_scope(|| {
            if thread::panicking() {
                tracing::error!(target: "vox.server.request", "{method} {path} failed after {elapsed} ms");
            }
            if !QUIET_PATHS.contains(&path.as_str()) {
                tracing::info!(target: "vox.server.request", "{method} {path} -> {status} ({elapsed} ms)");
            }
        });
    }
}

fn incoming(headers: &HeaderMap) -> Option<HeaderValue> {
    let value = headers.get(&REQUEST_ID)?.to_str().ok()?.trim();
    if value.is_empty() {
        return None;
    }
    HeaderValue::from_str(value).ok()
}

fn generated() -> HeaderValue {
    let id = uuid::Uuid::new_v4().simple().to_string();
    HeaderValue::from_str(&id[..12]).expect("generated request ID is ASCII hex")
}

#[cfg(test)]
mod tests {
    use axum::{body::Body, http::StatusCode, routing::get, Router};
    use tower::ServiceExt;

    use super::*;

    async fn response_id(router: Router, path: &str, sent: Option<&str>) -> (StatusCode, String) {
        let mut request = axum::http::Request::builder().uri(path);
        if let Some(sent) = sent {
            request = request.header(REQUEST_ID, sent);
        }
        let response = super::super::with_request_policy(router, "")
            .unwrap()
            .oneshot(request.body(Body::empty()).unwrap())
            .await
            .unwrap();
        let id = response.headers()[REQUEST_ID].to_str().unwrap().to_owned();
        (response.status(), id)
    }

    fn is_generated(id: &str) -> bool {
        id.len() == 12 && id.bytes().all(|byte| byte.is_ascii_hexdigit())
    }

    fn routes() -> Router {
        Router::new().route("/ok", get(|| async { "ok" })).route(
            "/fails",
            get(|| async { StatusCode::INTERNAL_SERVER_ERROR }),
        )
    }

    #[tokio::test]
    async fn a_caller_id_is_trimmed_and_echoed() {
        let (status, id) = response_id(routes(), "/ok", Some("  caller-42 ")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(id, "caller-42");
    }

    #[tokio::test]
    async fn a_missing_or_blank_id_is_replaced_by_a_generated_one() {
        let (_, missing) = response_id(routes(), "/ok", None).await;
        let (_, blank) = response_id(routes(), "/ok", Some("   ")).await;
        assert!(is_generated(&missing), "{missing}");
        assert!(is_generated(&blank), "{blank}");
        assert_ne!(missing, blank);
    }

    #[tokio::test]
    async fn a_non_text_id_is_replaced_by_a_generated_one() {
        let mut request = axum::http::Request::builder()
            .uri("/ok")
            .body(Body::empty())
            .unwrap();
        request
            .headers_mut()
            .insert(REQUEST_ID, HeaderValue::from_bytes(b"caf\xe9").unwrap());
        let response = super::super::with_request_policy(routes(), "")
            .unwrap()
            .oneshot(request)
            .await
            .unwrap();
        assert!(is_generated(
            response.headers()[REQUEST_ID].to_str().unwrap()
        ));
    }

    #[tokio::test]
    async fn unknown_routes_and_errors_still_carry_the_id() {
        let (status, id) = response_id(routes(), "/missing", Some("rid-404")).await;
        assert_eq!((status, id.as_str()), (StatusCode::NOT_FOUND, "rid-404"));
        let (status, id) = response_id(routes(), "/fails", Some("rid-500")).await;
        assert_eq!(
            (status, id.as_str()),
            (StatusCode::INTERNAL_SERVER_ERROR, "rid-500")
        );
    }
}
