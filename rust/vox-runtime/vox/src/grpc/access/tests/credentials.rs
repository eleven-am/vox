//! Credential verification, request binding, and trusted peers over gRPC.

use super::{call, grpc_status, service, FakeIsis, TcpConnectInfo, SPEAK, TRANSCRIBE};
use tower::ServiceExt;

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
    let (control, defective) = isis.binding_assertions("POST", SPEAK);
    let response = service(isis.access.clone())
        .oneshot(call(SPEAK, Some(control)))
        .await
        .unwrap();
    assert_eq!(response.headers()["x-admitted"], "true", "intact binding");

    for (fields, assertion) in defective {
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
