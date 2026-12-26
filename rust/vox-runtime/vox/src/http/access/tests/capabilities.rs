//! HTTP capability checks for the protected route table.

use axum::http::{Method, StatusCode};

use super::{send, FakeIsis};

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
