//! Saved voices, their listing and their reference recordings after a restart.

use crate::http_client::{assert_wav, curl, reference_url};
use crate::http_registration::RegisteredVoices;
use crate::legacy_snapshot::LegacyVoice;
use crate::server::ServerInstance;
use serde_json::Value;
use std::path::Path;
use vox_tts::CHATTERBOX_MODEL;

/// Asserts the restarted server lists the default, imported and registered
/// voices with Python's fields and serves each voice's reference recording.
pub(crate) async fn verify_persisted_voices(
    server: &ServerInstance,
    legacy: &LegacyVoice,
    voices: &RegisteredVoices,
    first_wav: &Path,
) {
    let listing = curl(
        "GET",
        &format!("{}/audio/voices?model={CHATTERBOX_MODEL}", server.http),
        true,
        &[],
    )
    .await;
    assert_eq!(listing.code, 200);
    let listing: Value = serde_json::from_slice(&listing.body).unwrap();
    let listed = listing["voices"].as_array().unwrap();
    assert_eq!(listed.len(), 4);
    assert!(listed.iter().all(|voice| voice.get("model").is_none()
        && voice.get("gender").is_some()
        && voice.get("description").is_some()
        && voice.get("created_at").is_none()));
    assert!(listed.iter().any(|entry| entry["id"] == "reference"));
    let imported = listed
        .iter()
        .find(|entry| entry["id"] == legacy.id)
        .unwrap();
    assert_eq!(imported["language"], "en-gb");
    assert_eq!(imported["gender"], "female");
    assert_eq!(imported["description"], "Custom cloned voice");
    for id in [&voices.first, &voices.second] {
        assert!(listed
            .iter()
            .any(|entry| entry["id"] == id.as_str() && entry.get("wav").is_none()));
    }

    let imported_reference = curl("GET", &reference_url(&server.http, legacy.id), true, &[]).await;
    assert_wav(&imported_reference);
    assert_eq!(imported_reference.body, legacy.reference);
    let download = reference_url(&server.http, &voices.first);
    assert_eq!(curl("GET", &download, false, &[]).await.code, 401);
    let saved = curl("GET", &download, true, &[]).await;
    assert_wav(&saved);
    assert_eq!(saved.body, tokio::fs::read(first_wav).await.unwrap());
    let encoded_reference = curl(
        "GET",
        &reference_url(&server.http, &voices.second),
        true,
        &[],
    )
    .await;
    assert_wav(&encoded_reference);
}
