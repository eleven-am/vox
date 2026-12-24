//! Memory trim endpoints keep resident models and reject malformed requests.

use crate::client_processes::curl;
use crate::KEY;
use tokio::process::Command;

pub(crate) async fn verify_trim_contract(base_url: &str, memory: &serde_json::Value) {
    let bearer = format!("Authorization: Bearer {KEY}");
    let idle = format!("{base_url}/v1/system/trim");
    let trimmed: serde_json::Value = serde_json::from_slice(
        &curl([
            "-H",
            &bearer,
            "-H",
            "Content-Type: application/json",
            "-d",
            r#"{"min_idle_seconds":30}"#,
            &idle,
        ])
        .await,
    )
    .unwrap();
    assert_eq!(trimmed["trimmed"], serde_json::json!([]));
    let workers = |payload: &serde_json::Value| {
        payload["models"]
            .as_array()
            .unwrap()
            .iter()
            .map(|model| {
                (
                    model["name"].as_str().unwrap().to_owned(),
                    model["loaded_at"].clone(),
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(workers(&trimmed["memory"]), workers(memory));
    assert!(trimmed["memory"]["models"]
        .as_array()
        .unwrap()
        .iter()
        .all(|model| model["is_trimmable"] == false));

    let nonresident = format!("{base_url}/v1/models/chatterbox/trim");
    let noop: serde_json::Value =
        serde_json::from_slice(&curl(["-H", &bearer, "-X", "POST", &nonresident]).await).unwrap();
    assert_eq!(noop, serde_json::json!({"status":"success"}));
    for (url, body, expected) in [
        (format!("{base_url}/v1/models/kokoro/trim"), "{}", "400"),
        (idle, r#"{"min_idle_seconds":"bad"}"#, "422"),
    ] {
        let response = Command::new("curl")
            .args([
                "-sS",
                "--max-time",
                "10",
                "-H",
                &bearer,
                "-H",
                "Content-Type: application/json",
                "-d",
                body,
                "-o",
                "/dev/null",
                "-w",
                "%{http_code}",
                &url,
            ])
            .output()
            .await
            .unwrap();
        assert!(response.status.success());
        assert_eq!(response.stdout, expected.as_bytes());
    }
}
