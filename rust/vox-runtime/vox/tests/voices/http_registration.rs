//! Voice registration over HTTP, from a WAV and from an encoded recording.

use crate::http_client::{create, curl, register};
use crate::server::ServerInstance;
use serde_json::Value;
use std::path::Path;
use tokio::process::Command;

/// The two voices registered over HTTP.
pub(crate) struct RegisteredVoices {
    pub(crate) first: String,
    pub(crate) second: String,
}

/// Registers a voice from `wav` and one from `other` re-encoded as FLAC with
/// its metadata, after asserting an unauthorized registration is refused.
pub(crate) async fn register_two_voices(
    server: &ServerInstance,
    private: &Path,
    wav: &Path,
    other: &Path,
) -> RegisteredVoices {
    let response = register(&server.http, wav, "Not saved", false).await;
    assert_eq!(response.code, 401);
    let first = create(&server.http, wav, "First").await;
    let encoded = private.join("encoded-reference.flac");
    assert!(Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(other)
        .args(["-c:a", "flac"])
        .arg(&encoded)
        .status()
        .await
        .unwrap()
        .success());
    let audio_field = format!("audio_sample=@{};type=audio/flac", encoded.display());
    let second = curl(
        "POST",
        &format!("{}/audio/voices", server.http),
        true,
        &[
            "-F",
            "name=Second",
            "-F",
            &audio_field,
            "-F",
            "language=en-gb",
            "-F",
            "gender=female",
            "-F",
            "reference_text=An authorized test sample.",
        ],
    )
    .await;
    assert_eq!(second.code, 200);
    let created: Value = serde_json::from_slice(&second.body).unwrap();
    assert_eq!(created["language"], "en-gb");
    assert_eq!(created["gender"], "female");
    let second = created["id"].as_str().unwrap().to_owned();
    assert_ne!(first, second);
    RegisteredVoices { first, second }
}
