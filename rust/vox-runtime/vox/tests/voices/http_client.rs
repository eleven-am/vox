//! HTTP requests to the voice and speech endpoints, made with curl.

use crate::{isis, WAV_TEXT};
use serde_json::Value;
use std::path::Path;
use std::process::Output;
use tokio::process::Command;

/// The URL of the reference recording of saved voice `id`.
pub(crate) fn reference_url(base: &str, id: &str) -> String {
    format!("{base}/audio/voices/{id}/reference")
}

pub(crate) async fn create(base: &str, sample: &Path, name: &str) -> String {
    let response = register(base, sample, name, true).await;
    assert_eq!(response.code, 200);
    serde_json::from_slice::<Value>(&response.body).unwrap()["id"]
        .as_str()
        .unwrap()
        .into()
}

pub(crate) async fn register(base: &str, sample: &Path, name: &str, authorized: bool) -> Reply {
    let name = format!("name={name}");
    let audio = format!("audio_sample=@{}", sample.display());
    curl(
        "POST",
        &format!("{base}/audio/voices"),
        authorized,
        &["-F", &name, "-F", &audio],
    )
    .await
}

pub(crate) async fn speech(base: &str, model: &str, voice: Value) -> Reply {
    speech_at_speed(base, model, voice, 1.0).await
}

pub(crate) async fn speech_at_speed(base: &str, model: &str, voice: Value, speed: f32) -> Reply {
    let body = serde_json::json!({"input": WAV_TEXT, "model": model, "voice": voice, "speed": speed, "response_format": "wav"});
    curl(
        "POST",
        &format!("{base}/audio/speech"),
        true,
        &[
            "-H",
            "Content-Type: application/json",
            "-d",
            &body.to_string(),
        ],
    )
    .await
}

pub(crate) struct Reply {
    pub(crate) code: u16,
    pub(crate) body: Vec<u8>,
}

pub(crate) async fn curl(method: &str, url: &str, with_key: bool, args: &[&str]) -> Reply {
    let mut curl = Command::new("curl");
    if with_key {
        curl.args(["-H", &isis::header(method, url)]);
    }
    let Output {
        status,
        mut stdout,
        stderr,
    } = curl
        .args([
            "-sS",
            "--max-time",
            "180",
            "-w",
            "%{http_code}",
            "-X",
            method,
        ])
        .args(args)
        .arg(url)
        .kill_on_drop(true)
        .output()
        .await
        .unwrap();
    assert!(
        status.success(),
        "curl failed: {}",
        String::from_utf8_lossy(&stderr)
    );
    let marker = stdout.split_off(stdout.len() - 3);
    Reply {
        code: std::str::from_utf8(&marker).unwrap().parse().unwrap(),
        body: stdout,
    }
}

pub(crate) fn assert_wav(reply: &Reply) {
    assert_eq!(reply.code, 200);
    assert!(reply.body.starts_with(b"RIFF") && reply.body.len() > 44);
    assert!(reply.body[44..].iter().any(|byte| *byte != 0));
}
