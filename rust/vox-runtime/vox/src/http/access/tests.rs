//! Route dispatch tests and the request fixture shared by HTTP access tests.

mod bearer;
mod capabilities;
mod credentials;
mod websocket;

use axum::{
    body::{to_bytes, Body},
    extract::{ConnectInfo, Extension},
    http::{Method, Request as HttpRequest, StatusCode},
    routing::{get, post},
    Router,
};
use tower::Service;

use super::{guard, Access};
use crate::access::{testing::FakeIsis, Principal};

const DIRECT_PEER: &str = "192.0.2.1:1234";
const UNLISTED: &str = "/unlisted";

fn routes() -> Router {
    guard(
        Router::new()
            .route(
                "/v1/audio/speech",
                post(|| async { StatusCode::NO_CONTENT }),
            )
            .route(
                "/v1/audio/voices",
                get(|Extension(principal): Extension<Principal>| async move {
                    principal.caller.subject
                }),
            )
            .route(UNLISTED, get(|| async { StatusCode::NO_CONTENT }))
            .route("/health", get(|| async { StatusCode::NO_CONTENT })),
        Access::open(),
    )
}

async fn send(
    access: &Access,
    method: Method,
    path: &str,
    headers: &[(&str, String)],
) -> (StatusCode, serde_json::Value) {
    let accepted = || async { StatusCode::NO_CONTENT };
    let router = Router::new()
        .route("/v1/audio/transcriptions", post(accepted))
        .route("/v1/audio/transcriptions/stream", get(accepted))
        .route("/v1/audio/stream", get(accepted))
        .route("/v1/audio/speech", post(accepted))
        .route("/v1/audio/speech/stream", get(accepted))
        .route("/v1/audio/voices", get(accepted).post(accepted))
        .route("/v1/socket", get(accepted))
        .route("/v1/rtc/sessions", post(accepted))
        .route("/v1/models", get(accepted))
        .route("/health", get(accepted));
    let mut service = guard(router, access.clone()).into_service::<Body>();
    let peer = DIRECT_PEER.parse::<std::net::SocketAddr>().unwrap();
    let mut request = HttpRequest::builder()
        .method(method)
        .uri(path)
        .extension(ConnectInfo(peer));
    for (name, value) in headers {
        request = request.header(*name, value);
    }
    let response = service
        .call(request.body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), 4096).await.unwrap();
    (
        status,
        serde_json::from_slice(&body).unwrap_or(serde_json::Value::Null),
    )
}

#[tokio::test]
async fn health_stays_open() {
    let isis = FakeIsis::new().await;
    let (status, _) = send(&isis.access, Method::GET, "/health", &[]).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
}

#[tokio::test]
async fn an_open_server_admits_everyone_as_anonymous() {
    let mut service = routes().into_service::<Body>();
    let response = service
        .call(
            HttpRequest::get("/v1/audio/voices")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), 64).await.unwrap();
    assert_eq!(body, "anonymous");
}

#[tokio::test]
async fn a_route_the_table_does_not_list_is_not_run() {
    let mut service = routes().into_service::<Body>();
    let response = service
        .call(HttpRequest::get(UNLISTED).body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
}
