//! HTTP credential validation, request binding, and verification failures.

use std::{
    net::SocketAddr,
    sync::Arc,
    time::{Duration, SystemTime},
};

use axum::{
    body::Body,
    extract::ConnectInfo,
    http::{header, Method, Request as HttpRequest, StatusCode},
    routing::post,
    Router,
};
use isis_sdk::{CappedReplayStore, IssuerOptions};
use tower::Service;

use super::{guard, send, FakeIsis};
use crate::access::Keys;

#[tokio::test]
async fn a_missing_or_invalid_credential_is_refused_before_the_route_runs() {
    let isis = FakeIsis::new().await;
    let (status, body) = send(&isis.access, Method::POST, "/v1/audio/speech", &[]).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(
        body,
        serde_json::json!({"detail":"missing or invalid ISIS credential"})
    );
    let invalid = [("x-isis-assertion", "not.a.jwt".to_owned())];
    let (status, _) = send(&isis.access, Method::POST, "/v1/audio/speech", &invalid).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let bearer = [(header::AUTHORIZATION.as_str(), "Bearer anything".to_owned())];
    let (status, _) = send(&isis.access, Method::POST, "/v1/audio/speech", &bearer).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn raw_isis_headers_without_a_valid_assertion_are_refused() {
    let isis = FakeIsis::new().await;
    let spoofed = [
        ("x-isis-subject", "admin".to_owned()),
        ("x-isis-scopes", "vox:admin vox:speak".to_owned()),
        ("x-isis-user", "admin".to_owned()),
    ];
    let (status, _) = send(&isis.access, Method::POST, "/v1/audio/speech", &spoofed).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn assertions_that_do_not_verify_are_refused_with_401() {
    let isis = FakeIsis::new().await;
    let speaker = FakeIsis::caller("alice", &["vox:speak"], None);
    let late = isis.after_assertion_expiry().await;
    for (name, access, assertion) in [
        (
            "signed by another key",
            &isis.access,
            FakeIsis::assertion_from_another_key(&speaker),
        ),
        (
            "for another audience",
            &isis.access,
            isis.assertion_for_another_audience(&speaker),
        ),
        (
            "expired",
            &late,
            isis.bound(&speaker, "POST", "/v1/audio/speech"),
        ),
    ] {
        let headers = [("x-isis-assertion", assertion)];
        let (status, _) = send(access, Method::POST, "/v1/audio/speech", &headers).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{name}");
    }
    let valid = [(
        "x-isis-assertion",
        isis.bound(&speaker, "POST", "/v1/audio/speech"),
    )];
    let (status, _) = send(&isis.access, Method::POST, "/v1/audio/speech", &valid).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
}

#[tokio::test]
async fn the_gate_admits_service_and_user_keys_and_refuses_interactive_sessions() {
    let isis = FakeIsis::new().await;
    let session = FakeIsis::session("alice", &["vox:speak"]);
    let key = FakeIsis::caller("bob", &["vox:speak"], None);
    let service = FakeIsis::service_caller("readable", &["vox:speak"]);
    let path = "/v1/audio/speech";
    for (caller, expected) in [
        (&session, StatusCode::FORBIDDEN),
        (&key, StatusCode::NO_CONTENT),
        (&service, StatusCode::NO_CONTENT),
    ] {
        let headers = [("x-isis-assertion", isis.bound(caller, "POST", path))];
        let (status, _) = send(&isis.access, Method::POST, path, &headers).await;
        assert_eq!(status, expected, "{:?}", caller.credential);
    }
}

#[tokio::test]
async fn a_request_bound_assertion_admits_the_matching_http_operation_once() {
    let isis = FakeIsis::new().await;
    let caller = FakeIsis::caller("alice", &["vox:speak"], None);
    let path = "/v1/audio/speech";
    let assertion = isis.bound(&caller, "POST", path);
    let headers = [("x-isis-assertion", assertion)];
    let (status, _) = send(
        &isis.access,
        Method::POST,
        "/v1/audio/transcriptions",
        &headers,
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let (status, _) = send(&isis.access, Method::POST, path, &headers).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (status, _) = send(&isis.access, Method::POST, path, &headers).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn a_request_requires_binding_and_a_replay_id() {
    let isis = FakeIsis::new().await;
    let path = "/v1/audio/speech";
    let (control, defective) = isis.binding_assertions("POST", path);
    let headers = [("x-isis-assertion", control)];
    let (status, _) = send(&isis.access, Method::POST, path, &headers).await;
    assert_eq!(status, StatusCode::NO_CONTENT, "intact binding");

    for (fields, assertion) in defective {
        let headers = [("x-isis-assertion", assertion)];
        let (status, _) = send(&isis.access, Method::POST, path, &headers).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{fields:?}");
    }
}

#[tokio::test]
async fn voice_listing_head_requests_need_their_own_method_binding() {
    let isis = FakeIsis::new().await;
    let caller = FakeIsis::caller("alice", &["vox:speak"], None);
    let path = "/v1/audio/voices";
    let get = [("x-isis-assertion", isis.bound(&caller, "GET", path))];
    let (status, _) = send(&isis.access, Method::HEAD, path, &get).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let head = [("x-isis-assertion", isis.bound(&caller, "HEAD", path))];
    let (status, _) = send(&isis.access, Method::HEAD, path, &head).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
}

#[tokio::test]
async fn an_unloaded_key_set_answers_503_for_gated_routes_and_nothing_else() {
    let isis = FakeIsis::new().await;
    let speaker = FakeIsis::caller("alice", &["vox:speak"], None);
    let assertion = [(
        "x-isis-assertion",
        isis.bound(&speaker, "POST", "/v1/audio/speech"),
    )];
    let unloaded = isis.unloaded();
    let (status, _) = send(&unloaded, Method::POST, "/v1/audio/speech", &assertion).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let (status, _) = send(&unloaded, Method::GET, "/health", &[]).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
}

#[tokio::test]
async fn unavailable_replay_protection_returns_503_with_loaded_keys() {
    let store = CappedReplayStore::new(0, Arc::new(SystemTime::now));
    let isis = FakeIsis::with_options(IssuerOptions::new().replay_store(Arc::new(store))).await;
    assert_eq!(isis.access.keys().await, Keys::Loaded);
    let path = "/v1/audio/speech";
    let speaker = FakeIsis::caller("alice", &["vox:speak"], None);
    let headers = [("x-isis-assertion", isis.bound(&speaker, "POST", path))];
    let (status, body) = send(&isis.access, Method::POST, path, &headers).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        body,
        serde_json::json!({"detail":"ISIS verification is unavailable"})
    );
}

#[tokio::test]
async fn untrusted_peers_are_refused_even_with_a_valid_assertion() {
    let trusted: isis_sdk::IpPrefix = "10.244.0.0/24".parse().unwrap();
    let isis = FakeIsis::trusting(vec![trusted]).await;
    let speaker = FakeIsis::caller("alice", &["vox:speak"], Some(Duration::from_secs(60)));
    let mut service = guard(
        Router::new().route(
            "/v1/audio/speech",
            post(|| async { StatusCode::NO_CONTENT }),
        ),
        isis.access.clone(),
    )
    .into_service::<Body>();
    for (peer, expected) in [
        (Some("10.244.0.9:4000"), StatusCode::NO_CONTENT),
        (Some("192.168.1.9:4000"), StatusCode::FORBIDDEN),
        (None, StatusCode::FORBIDDEN),
    ] {
        let mut request = HttpRequest::post("/v1/audio/speech")
            .header(
                "x-isis-assertion",
                isis.bound(&speaker, "POST", "/v1/audio/speech"),
            )
            .body(Body::empty())
            .unwrap();
        if let Some(peer) = peer {
            let peer: SocketAddr = peer.parse().unwrap();
            request.extensions_mut().insert(ConnectInfo(peer));
        }
        assert_eq!(service.call(request).await.unwrap().status(), expected);
    }
}
