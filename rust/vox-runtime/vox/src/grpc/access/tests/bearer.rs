//! Bearer metadata follows the same capability table as gateway assertions.

use super::*;

async fn outcome(access: &Access, bearer: &str, assertion: Option<String>) -> String {
    let mut request = call(SPEAK, assertion);
    request.extensions_mut().insert(TcpConnectInfo {
        local_addr: None,
        remote_addr: Some("192.0.2.1:1234".parse().unwrap()),
    });
    request
        .headers_mut()
        .insert("authorization", bearer.parse().unwrap());
    let response = service(access.clone()).oneshot(request).await.unwrap();
    let headers = response.headers();
    headers
        .get("grpc-status")
        .unwrap_or_else(|| &headers["x-admitted"])
        .to_str()
        .unwrap()
        .to_owned()
}

#[tokio::test]
async fn bearer_metadata_maps_admission_and_refusals() {
    let isis = FakeIsis::new().await;
    let token = isis.bearer(&["vox:speak"]);
    assert_eq!(outcome(&isis.access, &token, None).await, "true");
    assert_eq!(
        outcome(&isis.access, &isis.bearer(&["vox:admin"]), None).await,
        "7"
    );
    let session = isis.session_bearer(&["vox:speak"]);
    assert_eq!(outcome(&isis.access, &session, None).await, "7");
    assert_eq!(outcome(&isis.access, "Bearer invalid", None).await, "16");
    assert_eq!(outcome(&isis.unloaded(), &token, None).await, "14");
}

#[tokio::test]
async fn untrusted_assertion_never_falls_back_to_bearer() {
    let isis = FakeIsis::trusting(vec!["10.244.0.0/24".parse().unwrap()]).await;
    let token = isis.bearer(&["vox:speak"]);
    let caller = FakeIsis::service_caller("gateway", &["vox:speak"]);
    assert_eq!(outcome(&isis.access, &token, None).await, "true");
    for assertion in [isis.bound(&caller, "POST", SPEAK), "forged".into()] {
        assert_eq!(outcome(&isis.access, &token, Some(assertion)).await, "7");
    }
}
