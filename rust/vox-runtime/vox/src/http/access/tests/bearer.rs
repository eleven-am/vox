//! Direct service credentials and the gateway's precedence over them.

use std::{
    net::SocketAddr,
    sync::Arc,
    time::{Duration, SystemTime},
};

use axum::{
    body::{to_bytes, Body},
    extract::{ConnectInfo, Extension},
    http::{Method, Request, StatusCode},
    routing::{get, post},
    Router,
};
use isis_sdk::{testing::TYPE_ACCESS_TOKEN, IssuerOptions};
use tower::ServiceExt;

use super::{guard, send, FakeIsis, Principal};
use crate::access::testing::AUDIENCE;

const SPEECH: &str = "/v1/audio/speech";
const AUTH: &str = "authorization";
const ASSERTION: &str = "x-isis-assertion";

#[tokio::test]
async fn bearer_grants_only_its_scopes_outside_the_proxy_network() {
    let isis = FakeIsis::trusting(vec!["10.244.0.0/24".parse().unwrap()]).await;
    for (scope, method, path) in [
        ("vox:speak", Method::POST, SPEECH),
        ("vox:transcribe", Method::POST, "/v1/audio/transcriptions"),
        ("vox:converse", Method::POST, "/v1/rtc/sessions"),
        ("vox:admin", Method::POST, "/v1/audio/voices"),
    ] {
        let headers = [(AUTH, isis.bearer(&[scope]))];
        let (status, _) = send(&isis.access, method.clone(), path, &headers).await;
        assert_eq!(status, StatusCode::NO_CONTENT, "{scope}");
        let (status, _) = send(&isis.access, Method::GET, "/v1/models", &headers).await;
        assert_eq!(status, StatusCode::NO_CONTENT, "{scope}");
        let (status, _) = send(&isis.access, method, path, &[(AUTH, isis.bearer(&[]))]).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{scope}");
    }
    let token = isis
        .issuer
        .sign(TYPE_ACCESS_TOKEN, oauth_claims(&isis))
        .unwrap();
    let headers = [(AUTH, format!("Bearer {token}"))];
    let (status, _) = send(&isis.access, Method::POST, "/v1/rtc/sessions", &headers).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn bearer_requires_a_valid_signed_access_token_for_vox() {
    let isis = FakeIsis::new().await;
    let caller = FakeIsis::service_caller("direct", &["vox:speak"]);
    let other = FakeIsis::new().await;
    let wrong_audience = isis
        .issuer
        .access_token_for("https://elsewhere.test", &caller, None)
        .unwrap();
    let mut claims = oauth_claims(&isis);
    claims.insert("iss".into(), "https://elsewhere.test".into());
    let wrong_issuer = isis.issuer.sign(TYPE_ACCESS_TOKEN, claims).unwrap();
    let assertion = isis.bound(&caller, "POST", SPEECH);
    for (case, value) in [
        ("audience", format!("Bearer {wrong_audience}")),
        ("issuer", format!("Bearer {wrong_issuer}")),
        ("signature", other.bearer(&["vox:speak"])),
        ("type", format!("Bearer {assertion}")),
    ] {
        let (status, _) = send(&isis.access, Method::POST, SPEECH, &[(AUTH, value)]).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{case}");
    }
}

#[tokio::test]
async fn bearer_expiry_differs_from_unavailable_keys() {
    let isis = FakeIsis::new().await;
    let headers = [(AUTH, isis.bearer(&["vox:speak"]))];
    let clock = Arc::new(|| SystemTime::now() + Duration::from_secs(600));
    let late = FakeIsis::access_for(
        isis.issuer
            .issuer(IssuerOptions::new().clock(clock))
            .await
            .unwrap(),
    );
    let (status, _) = send(&late, Method::POST, SPEECH, &headers).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let (status, _) = send(&isis.unloaded(), Method::POST, SPEECH, &headers).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn assertion_alone_identifies_the_caller_even_with_another_bearer() {
    let isis = FakeIsis::new().await;
    let path = "/v1/audio/voices";
    let router = Router::new().route(
        path,
        get(|Extension(p): Extension<Principal>| async move { p.caller.subject }),
    );
    let caller = FakeIsis::service_caller("gateway", &["vox:speak"]);
    for bearer in [isis.bearer(&["vox:admin"]), "Bearer invalid".into()] {
        let request = Request::get(path)
            .header(ASSERTION, isis.bound(&caller, "GET", path))
            .header(AUTH, bearer)
            .body(Body::empty())
            .unwrap();
        let response = guard(router.clone(), isis.access.clone())
            .oneshot(request)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(to_bytes(response.into_body(), 64).await.unwrap(), "gateway");
    }
}

#[tokio::test]
async fn bearer_cannot_rescue_a_refused_assertion() {
    let isis = FakeIsis::trusting(vec!["10.244.0.0/24".parse().unwrap()]).await;
    let caller = FakeIsis::service_caller("gateway", &["vox:speak"]);
    let headers = [
        (ASSERTION, isis.bound(&caller, "POST", SPEECH)),
        (AUTH, isis.bearer(&["vox:speak"])),
    ];
    let (status, _) = send(&isis.access, Method::POST, SPEECH, &headers).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn bearer_cannot_override_invalid_or_underscoped_assertions_from_a_trusted_peer() {
    let isis = FakeIsis::new().await;
    let caller = FakeIsis::service_caller("gateway", &["vox:transcribe"]);
    for (assertion, expected) in [
        (String::new(), StatusCode::UNAUTHORIZED),
        ("bad".into(), StatusCode::UNAUTHORIZED),
        (isis.bound(&caller, "POST", SPEECH), StatusCode::FORBIDDEN),
    ] {
        let headers = [(ASSERTION, assertion), (AUTH, isis.bearer(&["vox:speak"]))];
        let (status, _) = send(&isis.access, Method::POST, SPEECH, &headers).await;
        assert_eq!(status, expected);
    }
}

#[tokio::test]
async fn direct_requests_require_exactly_one_bearer() {
    let isis = FakeIsis::new().await;
    let token = isis.bearer(&["vox:speak"]);
    for headers in [
        vec![(AUTH, token.clone()), (AUTH, token.clone())],
        vec![(AUTH, token.replacen("Bearer", "DPoP", 1))],
    ] {
        let (status, _) = send(&isis.access, Method::POST, SPEECH, &headers).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }
}

fn oauth_claims(isis: &FakeIsis) -> serde_json::Map<String, serde_json::Value> {
    let mut claims = isis
        .issuer
        .standard_claims(AUDIENCE, Duration::from_secs(300));
    claims.extend([
        ("sub".into(), "svc_voice".into()),
        ("client_id".into(), "svc_voice".into()),
        ("subject_type".into(), "service".into()),
        ("scope".into(), "vox:speak".into()),
        ("groups".into(), serde_json::json!([])),
    ]);
    claims
}

#[tokio::test]
async fn issuer_access_tokens_without_a_credential_claim_work_outside_the_gateway() {
    let isis = FakeIsis::trusting(vec!["10.244.0.0/24".parse().unwrap()]).await;
    let token = isis
        .issuer
        .sign(TYPE_ACCESS_TOKEN, oauth_claims(&isis))
        .unwrap();
    let router = Router::new().route(
        SPEECH,
        post(|Extension(p): Extension<Principal>| async move { p.caller.subject }),
    );
    let peer: SocketAddr = super::DIRECT_PEER.parse().unwrap();
    let request = Request::post(SPEECH)
        .extension(ConnectInfo(peer))
        .header(AUTH, format!("Bearer {token}"))
        .body(Body::empty())
        .unwrap();
    let response = guard(router, isis.access.clone())
        .oneshot(request)
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        to_bytes(response.into_body(), 64).await.unwrap(),
        "svc_voice"
    );
}

#[tokio::test]
async fn identity_claims_and_sender_bound_access_tokens_are_not_bearers() {
    let isis = FakeIsis::new().await;
    for field in ["nonce", "at_hash"] {
        let mut claims = oauth_claims(&isis);
        claims.insert(field.to_owned(), "identity".into());
        let token = isis.issuer.sign(TYPE_ACCESS_TOKEN, claims).unwrap();
        let headers = [(AUTH, format!("Bearer {token}"))];
        let (status, _) = send(&isis.access, Method::POST, SPEECH, &headers).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{field}");
    }
    let caller = FakeIsis::service_caller("bound", &["vox:speak"]);
    let token = isis
        .issuer
        .access_token_for(AUDIENCE, &caller, Some("thumbprint"))
        .unwrap();
    let headers = [(AUTH, format!("Bearer {token}"))];
    let (status, _) = send(&isis.access, Method::POST, SPEECH, &headers).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn bearer_with_an_explicit_interactive_credential_is_forbidden() {
    let isis = FakeIsis::new().await;
    let headers = [(AUTH, isis.session_bearer(&["vox:speak"]))];
    let (status, _) = send(&isis.access, Method::POST, SPEECH, &headers).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
}
