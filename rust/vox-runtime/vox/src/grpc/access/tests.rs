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
    let wrong = Some(isis.assertion(&transcriber));
    assert_eq!(grpc_status(isis.access.clone(), SPEAK, wrong).await, "7");
    let right = Some(isis.assertion(&transcriber));
    let response = service(isis.access.clone())
        .oneshot(call(TRANSCRIBE, right))
        .await
        .unwrap();
    assert_eq!(response.headers()["x-admitted"], "true");
}

#[tokio::test]
async fn unloaded_keys_answer_unavailable_and_health_stays_open() {
    let isis = FakeIsis::new().await;
    let speaker = FakeIsis::caller("alice", &["vox:speak"], None);
    let assertion = Some(isis.assertion(&speaker));
    let unloaded = isis.unloaded();
    assert_eq!(grpc_status(unloaded.clone(), SPEAK, assertion).await, "14");
    let response = service(unloaded)
        .oneshot(call("/vox.HealthService/Health", None))
        .await
        .unwrap();
    assert_eq!(response.headers()["x-admitted"], "false");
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
async fn a_stream_ends_unauthenticated_when_the_credential_expires() {
    use http_body::Body as _;
    let isis = FakeIsis::new().await;
    let expiring = FakeIsis::caller("alice", &["vox:speak"], Some(Duration::from_secs(1)));
    let inner = tower::service_fn(|_request: Request<Body>| async move {
        let open = tokio_stream::pending::<Result<Bytes, std::io::Error>>();
        Ok::<_, Infallible>(Response::new(Body::new(AxumBody::from_stream(open))))
    });
    let mut service = AdmitCalls::new(isis.access.clone()).layer(inner);
    let response = service
        .call(call(SPEAK, Some(isis.assertion(&expiring))))
        .await
        .unwrap();
    let mut body = Box::pin(response.into_body());
    let frame = tokio::time::timeout(
        Duration::from_secs(5),
        std::future::poll_fn(|context| body.as_mut().poll_frame(context)),
    )
    .await
    .expect("the stream should end at the credential expiry")
    .unwrap()
    .unwrap();
    let trailers = frame.into_trailers().unwrap();
    assert_eq!(trailers["grpc-status"], "16");
}
