use axum::{
    body::{to_bytes, Body},
    http::Request,
    routing::post,
    Router,
};
use tower::Service;

use super::*;
use crate::{access::testing::FakeIsis, http::guard, rtc::registry::MAX_PENDING};

async fn post_ticket(isis: &FakeIsis, credential: Option<String>) -> (StatusCode, Value) {
    let router = Router::new()
        .route("/v1/socket/tickets", post(issue_ticket))
        .with_state(isis.access.clone());
    let mut service = guard(router, isis.access.clone()).into_service::<Body>();
    let mut request = Request::post("/v1/socket/tickets");
    if let Some(credential) = credential {
        request = request.header("x-isis-assertion", credential);
    }
    let response = service
        .call(request.body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), 4096).await.unwrap();
    (status, serde_json::from_slice(&body).unwrap_or(Value::Null))
}

#[tokio::test]
async fn socket_tickets_are_issued_beyond_the_rtc_session_limit() {
    let isis = FakeIsis::new().await;
    let caller = FakeIsis::caller("alice", &["vox:conversation"], None);
    for _ in 0..=MAX_PENDING {
        let (status, body) = post_ticket(&isis, Some(isis.assertion(&caller))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["socket_ticket_ttl_seconds"], 60);
        let ticket = body["socket_ticket"].as_str().unwrap();
        let owner = isis.access.tickets().redeem(ticket).unwrap();
        assert_eq!(owner.subject, "alice");
    }
}

#[tokio::test]
async fn a_socket_ticket_needs_the_conversation_scope() {
    let isis = FakeIsis::new().await;
    let (status, _) = post_ticket(&isis, None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let speaker = FakeIsis::caller("bob", &["vox:speak"], None);
    let (status, body) = post_ticket(&isis, Some(isis.assertion(&speaker))).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(body, json!({"detail":"scope vox:conversation is required"}));
}
