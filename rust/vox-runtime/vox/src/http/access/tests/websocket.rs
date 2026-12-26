//! WebSocket admission, protocol offers, and credential lifetime checks.

use std::time::{Duration, SystemTime};

use axum::{
    extract::ws::{Message, WebSocketUpgrade},
    http::{Method, StatusCode},
    routing::get,
    Router,
};
use tokio::{net::TcpListener, time::timeout};
use tokio_stream::StreamExt;
use tokio_tungstenite::{
    connect_async,
    tungstenite::{client::IntoClientRequest, Error, Message as Wire},
};

use super::{guard, send, FakeIsis};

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
async fn an_admitted_websocket_outlives_the_callers_credential() {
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
