//! API-key authentication of HTTP requests.

use std::sync::Arc;

use axum::{
    extract::{Request, State},
    http::StatusCode,
    middleware::Next,
    response::Response,
};

use super::ApiError;
use crate::auth;

/// Middleware that rejects a request without the configured `key` before
/// its route reads the body; with no key every request passes.
pub(super) async fn authenticate(
    State(key): State<Option<Arc<str>>>,
    request: Request,
    next: Next,
) -> Result<Response, ApiError> {
    check_key(key.as_deref(), &request)?;
    Ok(next.run(request).await)
}

/// Checks that `request` carries `key` as a bearer token, `x-api-key` header
/// or `api_key` query parameter. Fails with `401 Unauthorized`.
pub(super) fn check_key(key: Option<&str>, request: &Request) -> Result<(), ApiError> {
    if !auth::allowed_http(key, request.headers(), request.uri()) {
        return Err(ApiError::new(
            StatusCode::UNAUTHORIZED,
            "missing or invalid API key",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use axum::{
        body::{to_bytes, Body},
        http::Request as HttpRequest,
        middleware,
        routing::post,
        Router,
    };
    use tower::Service;

    use super::*;

    #[tokio::test]
    async fn authentication_rejects_before_the_route_reads_the_body() {
        let app = Router::new()
            .route("/audio", post(|| async { StatusCode::NO_CONTENT }))
            .layer(middleware::from_fn_with_state(
                Some(Arc::<str>::from("example")),
                authenticate,
            ));
        let mut service = app.into_service::<Body>();
        let denied = service
            .call(HttpRequest::post("/audio").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);
        let body = to_bytes(denied.into_body(), 1024).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            body,
            serde_json::json!({"detail":"missing or invalid API key"})
        );
        let accepted = service
            .call(
                HttpRequest::post("/audio")
                    .header("authorization", "Bearer example")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(accepted.status(), StatusCode::NO_CONTENT);
        for (bearer, key, expected) in [
            ("", "", StatusCode::NO_CONTENT),
            ("Bearer incorrect", "example", StatusCode::UNAUTHORIZED),
            ("", "incorrect", StatusCode::UNAUTHORIZED),
        ] {
            let response = service
                .call(
                    HttpRequest::post("/audio?api_key=exam%70le")
                        .header("authorization", bearer)
                        .header("x-api-key", key)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), expected);
        }
    }
}
