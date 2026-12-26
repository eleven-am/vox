use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{
    body::{Body as AxumBody, Bytes},
    http::Request as HttpRequest,
};
use tower::ServiceExt;

use super::*;
use crate::access::testing::FakeIsis;

const SPEAK: &str = "/vox.SynthesisService/Synthesize";
const TRANSCRIBE: &str = "/vox.TranscriptionService/Transcribe";

fn service(
    access: Access,
) -> impl Service<Request<Body>, Response = Response<Body>, Error = Infallible> + Clone {
    let inner = tower::service_fn(|request: Request<Body>| async move {
        let admitted = request.extensions().get::<Principal>().is_some();
        let mut response = Response::new(Body::empty());
        response
            .headers_mut()
            .insert("x-admitted", admitted.to_string().parse().unwrap());
        Ok::<_, Infallible>(response)
    });
    AdmitCalls::new(access).layer(inner)
}

fn call(path: &str, assertion: Option<String>) -> Request<Body> {
    let mut request = HttpRequest::post(path);
    if let Some(assertion) = assertion {
        request = request.header("x-isis-assertion", assertion);
    }
    request.body(Body::empty()).unwrap()
}

async fn grpc_status(access: Access, path: &str, assertion: Option<String>) -> String {
    let response = service(access)
        .oneshot(call(path, assertion))
        .await
        .unwrap();
    response.headers()["grpc-status"]
        .to_str()
        .unwrap_or_default()
        .to_owned()
}

#[tokio::test]
async fn missing_invalid_and_underscoped_credentials_are_refused_with_grpc_statuses() {
    let isis = FakeIsis::new().await;
    assert_eq!(grpc_status(isis.access.clone(), SPEAK, None).await, "16");
    let invalid = Some("not.a.jwt".to_owned());
    assert_eq!(grpc_status(isis.access.clone(), SPEAK, invalid).await, "16");
    let transcriber = FakeIsis::caller("bob", &["vox:transcribe"], None);
    let wrong = Some(isis.bound(&transcriber, "POST", SPEAK));
    assert_eq!(grpc_status(isis.access.clone(), SPEAK, wrong).await, "7");
    let right = Some(isis.bound(&transcriber, "POST", TRANSCRIBE));
    let response = service(isis.access.clone())
        .oneshot(call(TRANSCRIBE, right))
        .await
        .unwrap();
    assert_eq!(response.headers()["x-admitted"], "true");
}

#[tokio::test]
async fn each_scope_grants_its_capability_and_read_access() {
    let isis = FakeIsis::new().await;
    let operations = [
        (TRANSCRIBE, "vox:transcribe"),
        (SPEAK, "vox:speak"),
        ("/vox.RtcService/Control", "vox:converse"),
        ("/vox.SynthesisService/CreateVoice", "vox:admin"),
    ];
    let read = "/vox.ModelService/List";
    for (_, scope) in operations {
        let caller = FakeIsis::caller("alice", &[scope], None);
        for (operation, required) in operations {
            let response = service(isis.access.clone())
                .oneshot(call(
                    operation,
                    Some(isis.bound(&caller, "POST", operation)),
                ))
                .await
                .unwrap();
            if scope == required {
                assert_eq!(response.headers()["x-admitted"], "true");
            } else {
                assert_eq!(response.headers()["grpc-status"], "7");
            }
        }
        let response = service(isis.access.clone())
            .oneshot(call(read, Some(isis.bound(&caller, "POST", read))))
            .await
            .unwrap();
        assert_eq!(response.headers()["x-admitted"], "true");
    }
    let unrelated = FakeIsis::caller("alice", &["another:read"], None);
    assert_eq!(
        grpc_status(
            isis.access.clone(),
            read,
            Some(isis.bound(&unrelated, "POST", read))
        )
        .await,
        "7"
    );
}

#[tokio::test]
async fn unloaded_keys_answer_unavailable_and_health_stays_open() {
    let isis = FakeIsis::new().await;
    let speaker = FakeIsis::caller("alice", &["vox:speak"], None);
    let assertion = Some(isis.bound(&speaker, "POST", SPEAK));
    let unloaded = isis.unloaded();
    assert_eq!(grpc_status(unloaded.clone(), SPEAK, assertion).await, "14");
    let response = service(unloaded)
        .oneshot(call("/vox.HealthService/Health", None))
        .await
        .unwrap();
    assert_eq!(response.headers()["x-admitted"], "false");
}

#[tokio::test]
async fn unavailable_replay_protection_returns_unavailable_with_loaded_keys() {
    use std::time::SystemTime;

    use isis_sdk::{CappedReplayStore, IssuerOptions};

    use crate::access::Keys;

    let store = CappedReplayStore::new(0, Arc::new(SystemTime::now));
    let isis = FakeIsis::with_options(IssuerOptions::new().replay_store(Arc::new(store))).await;
    assert_eq!(isis.access.keys().await, Keys::Loaded);
    let speaker = FakeIsis::caller("alice", &["vox:speak"], None);
    let assertion = isis.bound(&speaker, "POST", SPEAK);
    let response = service(isis.access)
        .oneshot(call(SPEAK, Some(assertion)))
        .await
        .unwrap();
    let status = Status::from_header_map(response.headers()).unwrap();
    assert_eq!(status.code(), tonic::Code::Unavailable);
    assert_eq!(status.message(), "ISIS verification is unavailable");
    assert!(!response.headers().contains_key("x-admitted"));
}

#[tokio::test]
async fn unlisted_methods_reach_no_service() {
    let isis = FakeIsis::new().await;
    assert_eq!(
        grpc_status(isis.access.clone(), "/vox.Other/Method", None).await,
        "12"
    );
}

#[tokio::test]
async fn an_open_server_admits_anonymous_callers() {
    let response = service(Access::open())
        .oneshot(call(SPEAK, None))
        .await
        .unwrap();
    assert_eq!(response.headers()["x-admitted"], "true");
}

#[tokio::test]
async fn a_refused_call_does_not_poll_its_body() {
    let isis = FakeIsis::new().await;
    let polled = Arc::new(AtomicBool::new(false));
    let observed = polled.clone();
    let body = AxumBody::from_stream(async_stream::stream! {
        observed.store(true, Ordering::SeqCst);
        yield Ok::<Bytes, std::io::Error>(Bytes::new());
    });
    let request = HttpRequest::post(SPEAK).body(Body::new(body)).unwrap();
    let response = service(isis.access.clone()).oneshot(request).await.unwrap();
    assert_eq!(response.headers()["grpc-status"], "16");
    assert!(!polled.load(Ordering::SeqCst));
}

#[tokio::test]
async fn an_admitted_stream_outlives_the_callers_credential() {
    use http_body::Body as _;
    let isis = FakeIsis::new().await;
    let expiring = FakeIsis::caller("alice", &["vox:converse"], Some(Duration::from_secs(2)));
    let expiry = expiring.credential_expires.unwrap();
    let inner = tower::service_fn(move |_request: Request<Body>| async move {
        let stream = async_stream::stream! {
            yield Ok::<_, std::io::Error>(Bytes::from_static(b"before expiry"));
            let remaining = expiry.duration_since(std::time::SystemTime::now()).unwrap_or_default();
            tokio::time::sleep(remaining + Duration::from_millis(100)).await;
            yield Ok(Bytes::from_static(b"after expiry"));
        };
        Ok::<_, Infallible>(Response::new(Body::new(AxumBody::from_stream(stream))))
    });
    let response = AdmitCalls::new(isis.access.clone())
        .layer(inner)
        .oneshot(call(
            "/vox.RtcService/Control",
            Some(isis.bound(&expiring, "POST", "/vox.RtcService/Control")),
        ))
        .await
        .unwrap();
    let mut body = Box::pin(response.into_body());
    for expected in ["before expiry", "after expiry"] {
        let frame = tokio::time::timeout(
            Duration::from_secs(5),
            std::future::poll_fn(|context| body.as_mut().poll_frame(context)),
        )
        .await
        .unwrap()
        .unwrap()
        .unwrap();
        assert_eq!(frame.into_data().unwrap(), expected);
    }
    assert!(std::time::SystemTime::now() >= expiry);
}

#[tokio::test]
async fn assertions_that_do_not_verify_are_refused_unauthenticated() {
    let isis = FakeIsis::new().await;
    let speaker = FakeIsis::caller("alice", &["vox:speak"], None);
    let late = isis.after_assertion_expiry().await;
    for (name, access, assertion) in [
        (
            "signed by another key",
            isis.access.clone(),
            FakeIsis::assertion_from_another_key(&speaker),
        ),
        (
            "for another audience",
            isis.access.clone(),
            isis.assertion_for_another_audience(&speaker),
        ),
        ("expired", late, isis.bound(&speaker, "POST", SPEAK)),
    ] {
        assert_eq!(
            grpc_status(access, SPEAK, Some(assertion)).await,
            "16",
            "{name}"
        );
    }
}

#[tokio::test]
async fn spoofed_isis_headers_without_an_assertion_are_refused_unauthenticated() {
    let isis = FakeIsis::new().await;
    let mut request = call(SPEAK, None);
    for (name, value) in [
        ("x-isis-subject", "admin"),
        ("x-isis-scopes", "vox:admin vox:speak"),
        ("x-isis-user", "admin"),
    ] {
        request.headers_mut().insert(name, value.parse().unwrap());
    }
    let response = service(isis.access.clone()).oneshot(request).await.unwrap();
    assert_eq!(response.headers()["grpc-status"], "16");
    assert!(response.headers().get("x-admitted").is_none());
}

#[tokio::test]
async fn peers_outside_the_trusted_proxies_are_refused_permission_denied() {
    let trusted: isis_sdk::IpPrefix = "10.244.0.0/24".parse().unwrap();
    let isis = FakeIsis::trusting(vec![trusted]).await;
    let speaker = FakeIsis::caller("alice", &["vox:speak"], None);
    for (peer, expected) in [
        (Some("10.244.0.9:4000"), "0"),
        (Some("192.168.1.9:4000"), "7"),
        (None, "7"),
    ] {
        let mut request = call(SPEAK, Some(isis.bound(&speaker, "POST", SPEAK)));
        request.extensions_mut().insert(TcpConnectInfo {
            local_addr: None,
            remote_addr: peer.map(|peer| peer.parse().unwrap()),
        });
        let response = service(isis.access.clone()).oneshot(request).await.unwrap();
        let status = response
            .headers()
            .get("grpc-status")
            .map_or("0", |status| status.to_str().unwrap());
        assert_eq!(status, expected, "{peer:?}");
    }
}

#[tokio::test]
async fn a_request_bound_assertion_admits_the_matching_grpc_method_once() {
    let isis = FakeIsis::new().await;
    let caller = FakeIsis::caller("alice", &["vox:speak"], None);
    let bound = isis.bound(&caller, "POST", SPEAK);
    assert_eq!(
        grpc_status(isis.access.clone(), TRANSCRIBE, Some(bound.clone())).await,
        "16"
    );
    let response = service(isis.access.clone())
        .oneshot(call(SPEAK, Some(bound.clone())))
        .await
        .unwrap();
    assert_eq!(response.headers()["x-admitted"], "true");
    assert_eq!(grpc_status(isis.access, SPEAK, Some(bound)).await, "16");
}

#[tokio::test]
async fn grpc_requires_binding_and_a_replay_id_and_refuses_interactive_sessions() {
    let isis = FakeIsis::new().await;
    for (fields, assertion) in isis.incomplete_bindings("POST", SPEAK) {
        assert_eq!(
            grpc_status(isis.access.clone(), SPEAK, Some(assertion)).await,
            "16",
            "{fields:?}",
        );
    }
    let session = FakeIsis::session("alice", &["vox:speak"]);
    let assertion = isis.bound(&session, "POST", SPEAK);
    assert_eq!(grpc_status(isis.access, SPEAK, Some(assertion)).await, "7");
}
