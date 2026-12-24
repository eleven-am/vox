//! Chatterbox voices persist and resolve across HTTP and live gRPC on an isolated GPU.

#![cfg(target_os = "linux")]

mod grpc_creation;
mod grpc_deletion;
mod http_catalog;
mod http_client;
mod http_deletion;
mod http_persistence;
mod http_registration;
mod http_speech;
mod legacy_snapshot;
mod live_call;
mod server;

use crate::grpc_creation::{
    verify_grpc_voice_creation, verify_grpc_voice_creation_above_the_default_message_size,
};
use crate::grpc_deletion::verify_grpc_voice_deletion;
use crate::http_catalog::verify_model_and_preset_listing;
use crate::http_deletion::{delete_over_http, verify_grpc_deleted_voice_is_gone};
use crate::http_persistence::verify_persisted_voices;
use crate::http_registration::register_two_voices;
use crate::http_speech::verify_http_speech;
use crate::legacy_snapshot::import_legacy_voice;
use crate::live_call::LiveCall;
use crate::server::{required_env, ServerInstance};
use std::path::PathBuf;

pub(crate) const API_KEY: &str = "local-voices-acceptance";
pub(crate) const WAV_TEXT: &str = "The rain has finally stopped. Want to grab a coffee?";

#[tokio::test]
#[ignore = "requires bundled CUDA assets and two reference WAVs on an isolated GPU"]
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
    let legacy = import_legacy_voice(private.path(), &storage, &paths[0]).await;

    let server = ServerInstance::start(&assets, &storage, &paths[0]).await;
    verify_model_and_preset_listing(&server).await;
    let voices = register_two_voices(&server, private.path(), &paths[0], &paths[1]).await;
    server.stop().await;

    let server = ServerInstance::start(&assets, &storage, &paths[0]).await;
    verify_persisted_voices(&server, &legacy, &voices, &paths[0]).await;
    verify_http_speech(&server, &voices).await;

    let mut call = LiveCall::open(server.grpc.clone(), &voices.first).await;
    let first_audio = call.render("one", None).await.unwrap();
    let second_audio = call
        .render("two", Some(voices.second.clone()))
        .await
        .unwrap();
    let imported_audio = call
        .render("imported", Some(legacy.id.into()))
        .await
        .unwrap();
    assert!(!first_audio.is_empty() && !second_audio.is_empty());
    assert!(!imported_audio.is_empty());
    assert_ne!(first_audio, second_audio);

    verify_grpc_voice_creation(&server, &paths[1]).await;
    verify_grpc_voice_creation_above_the_default_message_size(&server).await;
    verify_grpc_voice_deletion(&server, &assets, &voices.first).await;
    verify_grpc_deleted_voice_is_gone(&server, &voices.first).await;
    assert_eq!(
        call.render("deleted", None).await.unwrap_err(),
        "command_invalid"
    );
    delete_over_http(&server, &voices).await;
    drop(call);
    server.stop().await;
}
