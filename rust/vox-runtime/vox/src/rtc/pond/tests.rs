use std::time::{Duration, SystemTime};

use axum::{
    http::{header, StatusCode},
    routing::get,
    Router,
};
use futures_util::{SinkExt, StreamExt};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    net::{TcpListener, TcpStream},
    time::timeout,
};
use tokio_tungstenite::{
    connect_async,
    tungstenite::{client::IntoClientRequest, http::Request, Error, Message},
};

use super::socket::{self, Socket};
use crate::{
    access::{
        testing::{FakeIsis, AUDIENCE},
        Access,
    },
    http::{guard, with_request_policy},
};

const PATH: &str = "/v1/socket";
const APP_ORIGIN: &str = "https://app.example";

async fn control_socket(access: Access) -> String {
    let routes = Router::new()
        .route(PATH, get(socket::upgrade))
        .with_state(Socket::new().await.unwrap());
    let app = with_request_policy(guard(routes, access), &format!("{APP_ORIGIN}, *")).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("ws://{}{PATH}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    url
}

fn upgrade(url: &str, offered: Option<&str>, origin: Option<&str>) -> Request<()> {
    let mut request = url.into_client_request().unwrap();
    if let Some(offered) = offered {
        request
            .headers_mut()
            .insert(header::SEC_WEBSOCKET_PROTOCOL, offered.parse().unwrap());
    }
    if let Some(origin) = origin {
        request
            .headers_mut()
            .insert(header::ORIGIN, origin.parse().unwrap());
    }
    request
}

async fn refused(request: Request<()>, expected: StatusCode) {
    match connect_async(request).await {
        Err(Error::Http(response)) => assert_eq!(response.status(), expected),
        _ => panic!("expected the upgrade to be refused with {expected}"),
    }
}

#[tokio::test]
async fn the_control_socket_requires_the_gateway_assertion_and_an_allowed_origin() {
    let isis = FakeIsis::new().await;
    let url = control_socket(isis.access.clone()).await;
    refused(
        upgrade(&url, Some("vox.v1"), Some(APP_ORIGIN)),
        StatusCode::UNAUTHORIZED,
    )
    .await;

    let service = FakeIsis::service_caller("browser-backend", &["vox:converse"]);
    let assertion = isis.bound(&service, "GET", PATH);
    let admitted = |origin| {
        let mut request = upgrade(&url, Some("other.v1, vox.v1"), origin);
        request
            .headers_mut()
            .insert("x-isis-assertion", assertion.parse().unwrap());
        request
    };

    for origin in ["https://unlisted.example", "null"] {
        refused(admitted(Some(origin)), StatusCode::FORBIDDEN).await;
    }
    let mut duplicate = admitted(Some(APP_ORIGIN));
    duplicate
        .headers_mut()
        .append(header::ORIGIN, AUDIENCE.parse().unwrap());
    refused(duplicate, StatusCode::FORBIDDEN).await;

    let (mut client, response) = connect_async(admitted(Some(APP_ORIGIN))).await.unwrap();
    assert_eq!(response.headers()[header::SEC_WEBSOCKET_PROTOCOL], "vox.v1");
    refused(admitted(None), StatusCode::UNAUTHORIZED).await;
    client.close(None).await.unwrap();
}

#[tokio::test]
async fn the_control_socket_refuses_interactive_sessions() {
    let isis = FakeIsis::new().await;
    let url = control_socket(isis.access.clone()).await;
    let caller = FakeIsis::session("alice", &["vox:converse"]);
    let mut request = upgrade(&url, Some("vox.v1"), Some(APP_ORIGIN));
    request.headers_mut().insert(
        "x-isis-assertion",
        isis.bound(&caller, "GET", PATH).parse().unwrap(),
    );
    refused(request, StatusCode::FORBIDDEN).await;
}

#[tokio::test]
async fn the_required_protocol_and_reserved_offer_are_checked_in_both_modes() {
    let isis = FakeIsis::new().await;
    let caller = FakeIsis::service_caller("browser-backend", &["vox:converse"]);
    for access in [isis.access.clone(), Access::open()] {
        let url = control_socket(access).await;
        for offered in [None, Some("other.v1")] {
            let mut request = upgrade(&url, offered, None);
            request.headers_mut().insert(
                "x-isis-assertion",
                isis.bound(&caller, "GET", PATH).parse().unwrap(),
            );
            refused(request, StatusCode::BAD_REQUEST).await;
        }
        let mut request = upgrade(&url, Some("vox.v1"), None);
        request.headers_mut().append(
            header::SEC_WEBSOCKET_PROTOCOL,
            "other.v1, ISIS.SOCKET.fixture".parse().unwrap(),
        );
        request.headers_mut().insert(
            "x-isis-assertion",
            isis.bound(&caller, "GET", PATH).parse().unwrap(),
        );
        refused(request, StatusCode::BAD_REQUEST).await;
    }
}

#[tokio::test]
async fn a_service_assertion_without_a_deadline_can_upgrade_using_split_protocol_headers() {
    let isis = FakeIsis::new().await;
    let url = control_socket(isis.access.clone()).await;
    let authority = url.parse::<axum::http::Uri>().unwrap();
    let host = authority.authority().unwrap().as_str();
    let caller = FakeIsis::service_caller("browser-backend", &["vox:converse"]);
    assert!(caller.credential_expires.is_none());
    let assertion = isis.bound(&caller, "GET", PATH);
    let mut stream = TcpStream::connect(host).await.unwrap();
    let request = format!(
        "GET {PATH} HTTP/1.1\r\nHost: {host}\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n\
         Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\
         Sec-WebSocket-Protocol: other.v1\r\nSec-WebSocket-Protocol: vox.v1\r\n\
         x-isis-assertion: {assertion}\r\n\r\n"
    );
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut lines = BufReader::new(stream).lines();
    let response = timeout(Duration::from_secs(5), async {
        let mut response = Vec::new();
        while let Some(line) = lines.next_line().await.unwrap() {
            if line.is_empty() {
                break;
            }
            response.push(line);
        }
        response
    })
    .await
    .unwrap();
    assert!(response[0].starts_with("HTTP/1.1 101 "));
    assert!(response
        .iter()
        .any(|line| line.eq_ignore_ascii_case("sec-websocket-protocol: vox.v1")));
}

#[tokio::test]
async fn the_admitted_control_socket_outlives_the_callers_credential() {
    let isis = FakeIsis::new().await;
    let url = control_socket(isis.access.clone()).await;
    let caller = FakeIsis::caller("alice", &["vox:converse"], Some(Duration::from_secs(2)));
    let expiry = caller.credential_expires.unwrap();
    let mut request = upgrade(&url, Some("vox.v1"), Some(APP_ORIGIN));
    request.headers_mut().insert(
        "x-isis-assertion",
        isis.bound(&caller, "GET", PATH).parse().unwrap(),
    );
    let (mut client, response) = connect_async(request).await.unwrap();
    assert_eq!(response.headers()[header::SEC_WEBSOCKET_PROTOCOL], "vox.v1");

    let remaining = expiry.duration_since(SystemTime::now()).unwrap_or_default();
    tokio::time::sleep(remaining + Duration::from_millis(100)).await;
    let payload = axum::body::Bytes::from_static(&[1, 2, 3]);
    client.send(Message::Ping(payload.clone())).await.unwrap();
    let pong = timeout(Duration::from_secs(5), async {
        while let Some(frame) = client.next().await {
            if let Message::Pong(body) = frame.unwrap() {
                return body;
            }
        }
        panic!("control socket closed before answering the ping");
    })
    .await
    .unwrap();
    assert_eq!(pong, payload);
}

#[tokio::test]
async fn a_loopback_browser_cannot_use_an_untrusted_host() {
    let url = control_socket(Access::open()).await;
    let mut rebound = upgrade(&url, Some("vox.v1"), Some("http://attacker.example"));
    rebound
        .headers_mut()
        .insert(header::HOST, "attacker.example".parse().unwrap());
    refused(rebound, StatusCode::FORBIDDEN).await;

    for host in ["localhost:11435", "127.0.0.1:11435", "[::1]:11435"] {
        let mut local = upgrade(&url, Some("vox.v1"), Some(&format!("http://{host}")));
        local
            .headers_mut()
            .insert(header::HOST, host.parse().unwrap());
        let (mut client, response) = connect_async(local).await.unwrap();
        assert_eq!(response.headers()[header::SEC_WEBSOCKET_PROTOCOL], "vox.v1");
        client.close(None).await.unwrap();
    }
}

#[tokio::test]
async fn bearer_can_upgrade_control_only_with_converse_and_an_allowed_origin() {
    let isis = FakeIsis::new().await;
    let url = control_socket(isis.access.clone()).await;
    let direct = |scope, origin| {
        let mut request = upgrade(&url, Some("vox.v1"), origin);
        request.headers_mut().insert(
            header::AUTHORIZATION,
            isis.bearer(&[scope]).parse().unwrap(),
        );
        request
    };
    refused(direct("vox:speak", None), StatusCode::FORBIDDEN).await;
    refused(direct("vox:converse", Some("null")), StatusCode::FORBIDDEN).await;
    let (mut client, response) = connect_async(direct("vox:converse", None)).await.unwrap();
    assert_eq!(response.headers()[header::SEC_WEBSOCKET_PROTOCOL], "vox.v1");
    client.close(None).await.unwrap();
}
