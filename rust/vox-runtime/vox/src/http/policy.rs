//! Shared HTTP policy for CORS, WebSocket origins, request IDs, and access logging.

use std::io;

use axum::{
    http::{header, uri::Authority, HeaderMap, HeaderValue, Method},
    middleware, Extension, Router,
};
use tower_http::cors::{AllowOrigin, CorsLayer};

use super::request_id::{request_id, REQUEST_ID};

/// Applies HTTP CORS, request IDs, and access logging to `router`. Installs
/// `BrowserOrigins` from the comma-separated `allowed_origins` for guarded
/// WebSocket upgrades. A wildcard allows any HTTP CORS origin. WebSocket
/// origin admission accepts explicit entries, the ISIS audience, or the
/// matching loopback origin in open mode.
/// Returns an error if a `VOX_CORS_ORIGINS` entry cannot be used as an HTTP
/// header value. `vox serve` calls [`check_cors_origins`] before binding any
/// listener.
pub fn with_request_policy(router: Router, allowed_origins: &str) -> io::Result<Router> {
    let origins = BrowserOrigins(origins(allowed_origins)?);
    let router = match cors(&origins.0) {
        Some(layer) => router.layer(layer),
        None => router,
    };
    Ok(router
        .layer(Extension(origins))
        .layer(middleware::from_fn(request_id)))
}

/// Checks that the comma-separated `allowed_origins` are valid for
/// [`with_request_policy`].
pub fn check_cors_origins(allowed_origins: &str) -> io::Result<()> {
    origins(allowed_origins).map(drop)
}

fn origins(config: &str) -> io::Result<Vec<HeaderValue>> {
    config
        .split(',')
        .map(str::trim)
        .filter(|origin| !origin.is_empty())
        .map(str::parse::<HeaderValue>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "Invalid VOX_CORS_ORIGINS"))
}

/// Additional browser origins configured for the HTTP server.
#[derive(Clone)]
pub(super) struct BrowserOrigins(Vec<HeaderValue>);

impl BrowserOrigins {
    /// Whether this browser origin appears explicitly in the WebSocket allowlist.
    fn allows(&self, origin: &HeaderValue) -> bool {
        self.0
            .iter()
            .any(|allowed| allowed != "*" && allowed == origin)
    }
}

/// Checks the origin for any guarded WebSocket upgrade. Clients may omit it.
/// A browser must send one non-null origin matching an explicit allowlist
/// entry, the configured ISIS audience, or the same HTTP origin on a loopback host
/// when ISIS is disabled.
pub(super) fn socket_origin_allowed(
    headers: &HeaderMap,
    audience: Option<&str>,
    allowed: Option<&BrowserOrigins>,
) -> bool {
    let mut origins = headers.get_all(header::ORIGIN).iter();
    let Some(origin) = origins.next() else {
        return true;
    };
    if origins.next().is_some() || origin == "null" {
        return false;
    }
    if allowed.is_some_and(|allowed| allowed.allows(origin)) {
        return true;
    }
    if let Some(audience) = audience {
        return origin == audience;
    }
    let Some(host) = headers
        .get(header::HOST)
        .and_then(|host| host.to_str().ok())
        .and_then(|host| host.parse::<Authority>().ok())
        .filter(|host| !host.as_str().contains('@'))
    else {
        return false;
    };
    let loopback = matches!(host.host(), "127.0.0.1" | "[::1]")
        || host.host().eq_ignore_ascii_case("localhost");
    loopback
        && origin
            .to_str()
            .ok()
            .and_then(|origin| origin.strip_prefix("http://"))
            == Some(host.as_str())
}

fn cors(origins: &[HeaderValue]) -> Option<CorsLayer> {
    if origins.is_empty() {
        return None;
    }
    let allowed = if origins.iter().any(|origin| origin == "*") {
        AllowOrigin::any()
    } else {
        AllowOrigin::list(origins.iter().cloned())
    };
    Some(
        CorsLayer::new()
            .allow_origin(allowed)
            .allow_methods([Method::GET, Method::POST, Method::DELETE, Method::OPTIONS])
            .allow_headers([header::AUTHORIZATION, header::CONTENT_TYPE, REQUEST_ID])
            .expose_headers([REQUEST_ID])
            .max_age(std::time::Duration::from_secs(600)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::Body,
        http::{Request as HttpRequest, StatusCode},
        routing::delete,
    };
    use tower::Service;

    use crate::access::testing::FakeIsis;

    #[tokio::test]
    async fn preflight_bypasses_admission_but_actual_browser_requests_still_need_a_credential() {
        let isis = FakeIsis::new().await;
        let routes = super::super::guard(
            Router::new().route(
                "/v1/audio/voices/{id}",
                delete(|| async { StatusCode::NO_CONTENT }),
            ),
            isis.access.clone(),
        );
        let mut service = with_request_policy(routes, " https://client.example ")
            .unwrap()
            .into_service::<Body>();
        let path = "/v1/audio/voices/test";
        let preflight = service
            .call(
                HttpRequest::builder()
                    .method(Method::OPTIONS)
                    .uri(path)
                    .header(header::ORIGIN, "https://client.example")
                    .header(header::ACCESS_CONTROL_REQUEST_METHOD, "DELETE")
                    .header(
                        header::ACCESS_CONTROL_REQUEST_HEADERS,
                        "authorization,x-request-id",
                    )
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(preflight.status().is_success());
        assert_eq!(
            preflight.headers()[header::ACCESS_CONTROL_ALLOW_ORIGIN],
            "https://client.example"
        );
        assert!(preflight.headers()[header::ACCESS_CONTROL_ALLOW_METHODS]
            .to_str()
            .unwrap()
            .split(',')
            .any(|method| method.trim() == "DELETE"));
        assert!(!preflight
            .headers()
            .contains_key(header::ACCESS_CONTROL_ALLOW_CREDENTIALS));
        let id = preflight.headers()[REQUEST_ID].to_str().unwrap();
        assert_eq!(id.len(), 12);
        assert!(id.bytes().all(|byte| byte.is_ascii_hexdigit()));

        for (origin, expected_origin) in [
            ("https://client.example", Some("https://client.example")),
            ("https://another.example", None),
        ] {
            let response = service
                .call(
                    HttpRequest::builder()
                        .method(Method::DELETE)
                        .uri(path)
                        .header(header::ORIGIN, origin)
                        .header(REQUEST_ID, "caller-104")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
            assert_eq!(response.headers()[REQUEST_ID], "caller-104");
            let allowed = response.headers().get(header::ACCESS_CONTROL_ALLOW_ORIGIN);
            assert_eq!(
                allowed.and_then(|value| value.to_str().ok()),
                expected_origin
            );
            assert_eq!(
                response.headers()[header::ACCESS_CONTROL_EXPOSE_HEADERS],
                "x-request-id"
            );
        }
        let accepted = service
            .call(
                HttpRequest::builder()
                    .method(Method::DELETE)
                    .uri(path)
                    .header(header::ORIGIN, "https://client.example")
                    .header(
                        "x-isis-assertion",
                        isis.bound(
                            &FakeIsis::caller("alice", &["vox:admin"], None),
                            "DELETE",
                            path,
                        ),
                    )
                    .header(REQUEST_ID, "caller-105")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(accepted.status(), StatusCode::NO_CONTENT);
        assert_eq!(accepted.headers()[REQUEST_ID], "caller-105");
    }
}
