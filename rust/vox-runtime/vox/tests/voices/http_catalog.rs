//! The model list and the Kokoro preset voices served over HTTP.

use crate::http_client::curl;
use crate::server::ServerInstance;
use serde_json::Value;
use vox_tts::CHATTERBOX_MODEL;

/// Asserts the three bundled models are listed and Kokoro's presets are listable.
pub(crate) async fn verify_model_and_preset_listing(server: &ServerInstance) {
    let models = curl("GET", &format!("{}/models", server.http), true, &[]).await;
    assert_eq!(models.code, 200);
    let models: Value = serde_json::from_slice(&models.body).unwrap();
    let names = models["models"]
        .as_array()
        .unwrap()
        .iter()
        .map(|model| model["name"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        [
            "parakeet-stt:tdt-0.6b-v3",
            "kokoro-tts:v1.0",
            CHATTERBOX_MODEL
        ]
    );
    let presets = curl(
        "GET",
        &format!("{}/audio/voices?model=kokoro-tts:v1.0", server.http),
        true,
        &[],
    )
    .await;
    assert_eq!(presets.code, 200);
    let presets: Value = serde_json::from_slice(&presets.body).unwrap();
    assert!(presets["voices"]
        .as_array()
        .unwrap()
        .iter()
        .any(|entry| entry["id"] == "af_heart"));
}
