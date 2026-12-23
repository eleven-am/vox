use std::io;

use axum::{
    extract::Request,
    http::{header, HeaderName, HeaderValue, Method},
    middleware::{self, Next},
    response::Response,
    Router,
};
use tower_http::cors::{AllowOrigin, CorsLayer};

const REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");
const API_KEY: HeaderName = HeaderName::from_static("x-api-key");

pub fn with_request_policy(router: Router, allowed_origins: &str) -> io::Result<Router> {
    let router = match cors(allowed_origins)? {
        Some(layer) => router.layer(layer),
        None => router,
    };
    Ok(router.layer(middleware::from_fn(request_id)))
}

fn cors(config: &str) -> io::Result<Option<CorsLayer>> {
    let origins = config
        .split(',')
        .map(str::trim)
        .filter(|origin| !origin.is_empty())
        .map(str::parse::<HeaderValue>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "Invalid VOX_CORS_ORIGINS"))?;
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
            .allow_headers([
                header::AUTHORIZATION,
                header::CONTENT_TYPE,
                API_KEY,
                REQUEST_ID,
            ])
            .expose_headers([REQUEST_ID])
            .max_age(std::time::Duration::from_secs(600)),
    ))
}

async fn request_id(mut request: Request, next: Next) -> Response {
    let id = request
        .headers()
        .get(&REQUEST_ID)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .and_then(|value| HeaderValue::from_str(value).ok())
        .unwrap_or_else(new_request_id);
    request.headers_mut().insert(REQUEST_ID, id.clone());
    let mut response = next.run(request).await;
    response.headers_mut().insert(REQUEST_ID, id);
    response
}

fn new_request_id() -> HeaderValue {
    let id = uuid::Uuid::new_v4().simple().to_string();
    HeaderValue::from_str(&id[..12]).expect("generated request ID is ASCII hex")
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

    #[tokio::test]
    async fn preflight_bypasses_auth_but_actual_browser_requests_still_need_a_key() {
        let routes = Router::new()
            .route(
                "/v1/audio/voices/{voice_id}",
                delete(|| async { StatusCode::NO_CONTENT }),
            )
            .layer(middleware::from_fn_with_state(
                Some(std::sync::Arc::<str>::from("example")),
                super::super::authenticate,
            ));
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
                    .header(header::AUTHORIZATION, "Bearer example")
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
