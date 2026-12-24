//! Chatterbox voices persist and resolve across HTTP and live gRPC on an isolated GPU.

#![cfg(target_os = "linux")]

mod grpc_deletion;
mod http_client;
mod live_call;
mod server;

use crate::grpc_deletion::verify_grpc_voice_deletion;
use crate::http_client::{assert_wav, create, curl, register, speech, speech_at_speed};
use crate::live_call::LiveCall;
use crate::server::{required_env, ServerInstance};
use serde_json::Value;
use std::path::PathBuf;
use tokio::process::Command;
use vox_tts::CHATTERBOX_MODEL;

pub(crate) const KEY: &str = "Authorization: Bearer local-voices-acceptance";
pub(crate) const WAV_TEXT: &str = "The rain has finally stopped. Want to grab a coffee?";

#[tokio::test]
#[ignore = "requires bundled CUDA assets and two consented reference WAVs on an isolated GPU"]
async fn chatterbox_voices_persist_and_resolve_across_http_and_live_grpc() {
    let assets = PathBuf::from(required_env("VOX_HTTP_TEST_ASSETS"));
    let paths = [
        PathBuf::from(required_env("VOX_VOICE_TEST_REFERENCE_A")),
        PathBuf::from(required_env("VOX_VOICE_TEST_REFERENCE_B")),
    ];
    assert_ne!(
        std::fs::read(&paths[0]).unwrap(),
        std::fs::read(&paths[1]).unwrap()
    );
    let private = tempfile::tempdir().unwrap();
    let storage = private.path().join("voices");
    let snapshot = private.path().join("python-voices");
    let legacy_id = "a123b456";
    let source = snapshot.join(legacy_id);
    tokio::fs::create_dir_all(&source).await.unwrap();
    tokio::fs::write(
        source.join("metadata.json"),
        serde_json::to_vec(&serde_json::json!({
            "id": legacy_id, "name": "Imported voice", "language": "en-gb", "gender": "female",
            "description": "Custom cloned voice", "created_at": 1760000000
        }))
        .unwrap(),
    )
    .await
    .unwrap();
    let original_reference = tokio::fs::read(&paths[0]).await.unwrap();
    tokio::fs::write(source.join("reference.wav"), &original_reference)
        .await
        .unwrap();
    assert_eq!(
        vox::import_python_voices(&snapshot, &storage, true)
            .await
            .unwrap(),
        1
    );
    let server = ServerInstance::start(&assets, &storage, &paths[0]).await;
    let models = curl(&format!("{}/models", server.http), true, &[]).await;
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
    for (with_key, consent, expected) in [(false, true, 401), (true, false, 400)] {
        let response = register(&server.http, &paths[0], "Not saved", with_key, consent).await;
        assert_eq!(response.code, expected);
    }
    let first = create(&server.http, &paths[0], "First").await;
    let encoded = private.path().join("encoded-reference.flac");
    assert!(Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(&paths[1])
        .args(["-c:a", "flac"])
        .arg(&encoded)
        .status()
        .await
        .unwrap()
        .success());
    let audio_field = format!("audio_sample=@{};type=audio/flac", encoded.display());
    let second = curl(
        &format!("{}/audio/voices", server.http),
        true,
        &[
            "-F",
            "name=Second",
            "-F",
            &audio_field,
            "-F",
            "consent_attested=true",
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
    server.stop().await;

    let server = ServerInstance::start(&assets, &storage, &paths[0]).await;
    let listing = curl(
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
        .find(|entry| entry["id"] == legacy_id)
        .unwrap();
    assert_eq!(imported["language"], "en-gb");
    assert_eq!(imported["gender"], "female");
    assert_eq!(imported["description"], "Custom cloned voice");
    let imported_reference = curl(
        &format!("{}/audio/voices/{legacy_id}/reference", server.http),
        true,
        &[],
    )
    .await;
    assert_wav(&imported_reference);
    assert_eq!(imported_reference.body, original_reference);
    let download = format!("{}/audio/voices/{first}/reference", server.http);
    assert_eq!(curl(&download, false, &[]).await.code, 401);
    let saved = curl(&download, true, &[]).await;
    assert_wav(&saved);
    assert_eq!(saved.body, tokio::fs::read(&paths[0]).await.unwrap());
    let encoded_reference = curl(
        &format!("{}/audio/voices/{second}/reference", server.http),
        true,
        &[],
    )
    .await;
    assert_wav(&encoded_reference);
    for id in [&first, &second] {
        assert!(listed
            .iter()
            .any(|entry| entry["id"] == id.as_str() && entry.get("wav").is_none()));
    }

    let first_http = speech(
        &server.http,
        CHATTERBOX_MODEL,
        serde_json::json!({"id": first}),
    )
    .await;
    let second_http = speech(
        &server.http,
        CHATTERBOX_MODEL,
        serde_json::json!({"id": second}),
    )
    .await;
    assert_wav(&first_http);
    assert_wav(&second_http);
    assert_ne!(first_http.body, second_http.body);
    let unload_url = format!("{}/models/unload_idle", server.http);
    let unload = curl(&unload_url, true, &["-X", "POST"]).await;
    assert_eq!(unload.code, 200);
    let unloaded: Value = serde_json::from_slice(&unload.body).unwrap();
    assert_eq!(unloaded["unloaded"], serde_json::json!([CHATTERBOX_MODEL]));
    assert_eq!(unloaded["memory"]["idle_trim_seconds"], 0);
    assert!(!unloaded["memory"]["models"]
        .as_array()
        .unwrap()
        .iter()
        .any(|model| model["name"] == "chatterbox-tts-turbo"));
    let slower = speech_at_speed(
        &server.http,
        CHATTERBOX_MODEL,
        serde_json::json!({"id": first}),
        0.5,
    )
    .await;
    assert_wav(&slower);
    assert!(slower.body.len() > first_http.body.len() * 3 / 2);
    let without_chatterbox = speech(&server.http, "", serde_json::json!({"id": &first})).await;
    assert_eq!(without_chatterbox.code, 400);
    assert_wav(
        &speech(
            &server.http,
            CHATTERBOX_MODEL,
            serde_json::json!("reference"),
        )
        .await,
    );
    assert_wav(
        &speech(
            &server.http,
            "kokoro-tts:v1.0",
            serde_json::json!("af_heart"),
        )
        .await,
    );

    let mut call = LiveCall::open(server.grpc.clone(), &first).await;
    let first_audio = call.render("one", None).await.unwrap();
    let audio = call.render("two", Some(second.clone())).await.unwrap();
    let imported_audio = call
        .render("imported", Some(legacy_id.into()))
        .await
        .unwrap();
    assert!(!first_audio.is_empty() && !audio.is_empty());
    assert!(!imported_audio.is_empty());
    assert_ne!(first_audio, audio);

    verify_grpc_voice_deletion(&server, &assets, &first).await;
    assert_eq!(curl(&download, true, &[]).await.code, 404);
    let rejected = speech(
        &server.http,
        CHATTERBOX_MODEL,
        serde_json::json!({"id": &first}),
    )
    .await;
    assert_eq!(rejected.code, 400);
    assert_eq!(
        call.render("deleted", None).await.unwrap_err(),
        "command_invalid"
    );
    let deleted = curl(
        &format!("{}/audio/voices/{second}", server.http),
        true,
        &["-X", "DELETE"],
    )
    .await;
    assert_eq!(deleted.code, 200);
    let deleted: Value = serde_json::from_slice(&deleted.body).unwrap();
    assert_eq!(deleted, serde_json::json!({"id": second, "deleted": true}));
    drop(call);
    server.stop().await;
}
