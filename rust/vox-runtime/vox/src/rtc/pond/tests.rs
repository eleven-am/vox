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
    let caller = FakeIsis::caller("alice", &["vox:converse"], None);
    for _ in 0..=MAX_PENDING {
        let (status, body) = post_ticket(
            &isis,
            Some(isis.bound(&caller, "POST", "/v1/socket/tickets")),
        )
        .await;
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
    let (status, body) = post_ticket(
        &isis,
        Some(isis.bound(&speaker, "POST", "/v1/socket/tickets")),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(body, json!({"detail":"scope vox:converse is required"}));
}

#[tokio::test]
async fn a_ticketed_rtc_owner_outlives_the_minting_credential() {
    use std::time::SystemTime;

    use crate::{
        access::Capability,
        rtc::{registry::Registry, Control, Ice},
    };

    let isis = FakeIsis::new().await;
    let caller = FakeIsis::caller("alice", &["vox:converse"], Some(Duration::from_secs(2)));
    let credential_expiry = caller.credential_expires.unwrap();
    let path = "/v1/rtc/sessions";
    let request = Request::post(path)
        .header("x-isis-assertion", isis.bound(&caller, "POST", path))
        .body(())
        .unwrap();
    let admitted = isis
        .access
        .admit(request, |_| None, Capability::Converse)
        .await
        .unwrap();
    let principal = admitted
        .extensions()
        .get::<crate::access::Principal>()
        .unwrap();
    let registry = Registry::new(Ice::default());
    let opened = bootstrap::open(&registry, isis.access.tickets(), None, principal.owner())
        .ok()
        .expect("an admitted caller can create an RTC session");
    let remaining = credential_expiry
        .duration_since(SystemTime::now())
        .unwrap_or_default();
    tokio::time::sleep(remaining + Duration::from_millis(100)).await;
    let owner = isis.access.tickets().redeem(&opened.ticket.value).unwrap();
    let attachment = registry
        .attach(&opened.session.session_id, Control::PondSocket, &owner)
        .unwrap();
    assert!(attachment.media);
    assert_eq!(attachment.owner, principal.owner());
}
