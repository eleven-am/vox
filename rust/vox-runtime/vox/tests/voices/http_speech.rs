//! Speech synthesized over HTTP with saved voices, including after the idle model unloads.

use crate::http_client::{assert_wav, curl, speech, speech_at_speed};
use crate::http_registration::RegisteredVoices;
use crate::server::ServerInstance;
use serde_json::{json, Value};
use vox_tts::CHATTERBOX_MODEL;

/// Asserts each saved voice speaks differently, a voice reloads Chatterbox
/// after an idle unload, and voices and presets resolve only for their model.
pub(crate) async fn verify_http_speech(server: &ServerInstance, voices: &RegisteredVoices) {
    let first = &voices.first;
    let first_speech = speech(&server.http, CHATTERBOX_MODEL, json!({"id": first})).await;
    let second_speech = speech(&server.http, CHATTERBOX_MODEL, json!({"id": voices.second})).await;
    assert_wav(&first_speech);
    assert_wav(&second_speech);
    assert_ne!(first_speech.body, second_speech.body);
    let unload_url = format!("{}/models/unload_idle", server.http);
    let unload = curl(&unload_url, true, &["-X", "POST"]).await;
    assert_eq!(unload.code, 200);
    let unloaded: Value = serde_json::from_slice(&unload.body).unwrap();
    assert_eq!(unloaded["unloaded"], json!([CHATTERBOX_MODEL]));
    assert_eq!(unloaded["memory"]["idle_trim_seconds"], 0);
    assert!(!unloaded["memory"]["models"]
        .as_array()
        .unwrap()
        .iter()
        .any(|model| model["name"] == "chatterbox-tts-turbo"));
    let slower = speech_at_speed(&server.http, CHATTERBOX_MODEL, json!({"id": first}), 0.5).await;
    assert_wav(&slower);
    assert!(slower.body.len() > first_speech.body.len() * 3 / 2);
    let without_chatterbox = speech(&server.http, "", json!({"id": first})).await;
    assert_eq!(without_chatterbox.code, 400);
    assert_wav(&speech(&server.http, CHATTERBOX_MODEL, json!("reference")).await);
    assert_wav(&speech(&server.http, "kokoro-tts:v1.0", json!("af_heart")).await);
}
