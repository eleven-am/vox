//! Layers every HTTP route shares: CORS and the request-ID middleware.

use std::io;

use axum::{
    http::{header, HeaderValue, Method},
    middleware, Router,
};
use tower_http::cors::{AllowOrigin, CorsLayer};

use super::request_id::{request_id, REQUEST_ID};

/// Wraps `router` with the layers every HTTP route shares: CORS for the
/// comma-separated `allowed_origins` (none when empty, any for `*`) and the
/// request-ID and access-log middleware. Fails on an invalid origin; `vox
/// serve` checks its origins with [`check_cors_origins`] before any listener
/// binds, and the check here guards library callers.
pub fn with_request_policy(router: Router, allowed_origins: &str) -> io::Result<Router> {
    let router = match cors(allowed_origins)? {
        Some(layer) => router.layer(layer),
        None => router,
    };
    Ok(router.layer(middleware::from_fn(request_id)))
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

fn cors(config: &str) -> io::Result<Option<CorsLayer>> {
    let origins = origins(config)?;
    if origins.is_empty() {
        return Ok(None);
    }
    let allowed = if origins.iter().any(|origin| origin == "*") {
        AllowOrigin::any()
    } else {
        AllowOrigin::list(origins)
    };
    Ok(Some(
        CorsLayer::new()
            .allow_origin(allowed)
            .allow_methods([Method::GET, Method::POST, Method::DELETE, Method::OPTIONS])
            .allow_headers([header::AUTHORIZATION, header::CONTENT_TYPE, REQUEST_ID])
            .expose_headers([REQUEST_ID])
            .max_age(std::time::Duration::from_secs(600)),
    ))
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
