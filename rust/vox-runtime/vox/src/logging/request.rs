//! A common request ID and tracing span for HTTP and gRPC.
use axum::http::{HeaderMap, HeaderName, HeaderValue};
use tracing::Span;

/// The caller-supplied correlation header.
pub(crate) const REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");

/// Keeps a nonblank caller ID or creates twelve hexadecimal digits.
pub(crate) fn request_span(headers: &HeaderMap) -> (HeaderValue, Span) {
    let id = incoming(headers).unwrap_or_else(generated);
    let span = tracing::info_span!("request", rid = %String::from_utf8_lossy(id.as_bytes()));
    (id, span)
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
