use std::time::Duration;

mod credentials;

use axum::{
    body::{to_bytes, Body},
    extract::Extension,
    http::{Method, Request as HttpRequest, StatusCode},
    routing::{get, post},
    Router,
};
use tower::Service;

use super::*;
use crate::access::{testing::FakeIsis, Principal};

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
    let mut request = HttpRequest::builder().method(method).uri(path);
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
async fn all_guarded_upgrades_refuse_a_reserved_offer_before_admission() {
    let isis = FakeIsis::new().await;
    for (path, scope) in [
        ("/v1/audio/stream", "vox:transcribe"),
        ("/v1/audio/transcriptions/stream", "vox:transcribe"),
        ("/v1/audio/speech/stream", "vox:speak"),
        ("/v1/socket", "vox:converse"),
    ] {
        let caller = FakeIsis::service_caller("app", &[scope]);
        let headers = [
            ("upgrade", "WebSocket".to_owned()),
            ("sec-websocket-protocol", "vox.v1".to_owned()),
            ("x-isis-assertion", isis.bound(&caller, "GET", path)),
        ];
        let mut leftover = headers.to_vec();
        leftover.push((
            "sec-websocket-protocol",
            "other.v1, \tIsIs.SoCkEt.fixture".to_owned(),
        ));
        let (status, body) = send(&isis.access, Method::GET, path, &leftover).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path}");
        assert_eq!(
            body,
            serde_json::json!({"detail": "ISIS socket protocol reached Vox"})
        );

        let (status, _) = send(&isis.access, Method::GET, path, &headers).await;
        assert_eq!(status, StatusCode::NO_CONTENT, "{path}");
    }
}

#[tokio::test]
async fn the_scope_table_decides_what_each_caller_may_do() {
    let isis = FakeIsis::new().await;
    let speaker = FakeIsis::caller("alice", &["vox:speak"], None);
    let assertion = [(
        "x-isis-assertion",
        isis.bound(&speaker, "POST", "/v1/audio/speech"),
    )];
    let (status, _) = send(&isis.access, Method::POST, "/v1/audio/speech", &assertion).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let assertion = [(
        "x-isis-assertion",
        isis.bound(&speaker, "GET", "/v1/audio/voices"),
    )];
    let (status, _) = send(&isis.access, Method::GET, "/v1/audio/voices", &assertion).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let transcriber = FakeIsis::caller("bob", &["vox:transcribe"], None);
    let assertion = [(
        "x-isis-assertion",
        isis.bound(&transcriber, "POST", "/v1/audio/speech"),
    )];
    let (status, body) = send(&isis.access, Method::POST, "/v1/audio/speech", &assertion).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(
        body,
        serde_json::json!({"detail":"scope vox:speak is required"})
    );
}

#[tokio::test]
async fn each_scope_grants_its_capability_and_read_access() {
    let isis = FakeIsis::new().await;
    let operations = [
        (Method::POST, "/v1/audio/transcriptions", "vox:transcribe"),
        (Method::GET, "/v1/audio/voices", "vox:speak"),
        (Method::POST, "/v1/rtc/sessions", "vox:converse"),
        (Method::POST, "/v1/audio/voices", "vox:admin"),
    ];
    for (_, _, scope) in &operations {
        let caller = FakeIsis::caller("alice", &[*scope], None);
        for (method, path, required) in &operations {
            let assertion = [(
                "x-isis-assertion",
                isis.bound(&caller, method.as_str(), path),
            )];
            let (status, _) = send(&isis.access, method.clone(), path, &assertion).await;
            let expected = if scope == required {
                StatusCode::NO_CONTENT
            } else {
                StatusCode::FORBIDDEN
            };
            assert_eq!(status, expected, "{scope} {method} {path}");
        }
        let assertion = [("x-isis-assertion", isis.bound(&caller, "GET", "/v1/models"))];
        let (status, _) = send(&isis.access, Method::GET, "/v1/models", &assertion).await;
        assert_eq!(status, StatusCode::NO_CONTENT, "{scope}");
    }
    let caller = FakeIsis::caller(
        "alice",
        &["vox:voices.write", "vox:models.read", "vox:conversation"],
        None,
    );
    for (method, path, _) in operations {
        let assertion = [(
            "x-isis-assertion",
            isis.bound(&caller, method.as_str(), path),
        )];
        let (status, _) = send(&isis.access, method.clone(), path, &assertion).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{method} {path}");
    }
    let assertion = [("x-isis-assertion", isis.bound(&caller, "GET", "/v1/models"))];
    let (status, body) = send(&isis.access, Method::GET, "/v1/models", &assertion).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(
        body,
        serde_json::json!({"detail": "one of vox:transcribe, vox:speak, vox:converse, vox:admin is required"})
    );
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
    use std::{sync::Arc, time::SystemTime};

    use isis_sdk::{CappedReplayStore, IssuerOptions};

    use crate::access::Keys;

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
async fn the_control_socket_requires_an_isis_conversation_assertion() {
    let isis = FakeIsis::new().await;
    let path = "/v1/socket";
    let (status, _) = send(&isis.access, Method::GET, path, &[]).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let (status, _) = send(&isis.access, Method::GET, "/v1/socket?ticket=legacy", &[]).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    for (scope, expected) in [
        ("vox:speak", StatusCode::FORBIDDEN),
        ("vox:converse", StatusCode::NO_CONTENT),
    ] {
        let caller = FakeIsis::service_caller("browser-backend", &[scope]);
        let assertion = [("x-isis-assertion", isis.bound(&caller, "GET", path))];
        let (status, _) = send(&isis.access, Method::GET, path, &assertion).await;
        assert_eq!(status, expected, "{scope}");
    }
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

#[tokio::test]
async fn an_admitted_websocket_outlives_the_callers_credential() {
    use std::time::SystemTime;

    use axum::extract::ws::{Message, WebSocketUpgrade};
    use tokio::{net::TcpListener, time::timeout};
    use tokio_stream::StreamExt;
    use tokio_tungstenite::{
        connect_async,
        tungstenite::{client::IntoClientRequest, Error, Message as Wire},
    };

    let isis = FakeIsis::new().await;
    let caller = FakeIsis::caller("alice", &["vox:speak"], Some(Duration::from_secs(2)));
    let expiry = caller.credential_expires.unwrap();
    let path = "/v1/audio/speech/stream";
    let router = Router::new().route(
        path,
        get(move |upgrade: WebSocketUpgrade| async move {
            upgrade.on_upgrade(move |mut ws| async move {
                let remaining = expiry.duration_since(SystemTime::now()).unwrap_or_default();
                tokio::time::sleep(remaining + Duration::from_millis(100)).await;
                ws.send(Message::Text("after expiry".into())).await.unwrap();
            })
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("ws://{}{path}", listener.local_addr().unwrap());
    let app = guard(router, isis.access.clone());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    assert!(matches!(
        connect_async(&url).await,
        Err(Error::Http(response)) if response.status() == 401
    ));
    let mut request = url.into_client_request().unwrap();
    request.headers_mut().insert(
        "x-isis-assertion",
        isis.bound(&caller, "GET", path).parse().unwrap(),
    );
    let (mut client, _) = connect_async(request).await.unwrap();
    let next = timeout(Duration::from_secs(5), client.next())
        .await
        .unwrap();
    assert_eq!(next.unwrap().unwrap(), Wire::Text("after expiry".into()));
    assert!(SystemTime::now() >= expiry);
}
