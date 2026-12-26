//! Voice deletion as seen over HTTP.

use crate::http_client::{curl, reference_url, speech};
use crate::http_registration::RegisteredVoices;
use crate::server::ServerInstance;
use serde_json::{json, Value};
use vox_tts::CHATTERBOX_MODEL;

/// Asserts the voice deleted over gRPC no longer downloads or speaks.
pub(crate) async fn verify_grpc_deleted_voice_is_gone(server: &ServerInstance, id: &str) {
    assert_eq!(
        curl("GET", &reference_url(&server.http, id), true, &[])
            .await
            .code,
        404
    );
    let rejected = speech(&server.http, CHATTERBOX_MODEL, json!({"id": id})).await;
    assert_eq!(rejected.code, 400);
}

/// Deletes the second voice over HTTP and asserts the acknowledgement.
pub(crate) async fn delete_over_http(server: &ServerInstance, voices: &RegisteredVoices) {
    let deleted = curl(
        "DELETE",
        &format!("{}/audio/voices/{}", server.http, voices.second),
        true,
        &[],
    )
    .await;
    assert_eq!(deleted.code, 200);
    let deleted: Value = serde_json::from_slice(&deleted.body).unwrap();
    assert_eq!(deleted, json!({"id": voices.second, "deleted": true}));
}
