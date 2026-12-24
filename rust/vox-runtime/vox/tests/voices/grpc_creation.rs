//! Voice creation over gRPC requires authentication and registers a listable, deletable voice.

use crate::server::{with_key, ServerInstance};
use std::path::Path;
use vox::grpc::wire;
use vox::grpc::wire::synthesis_service_client::SynthesisServiceClient;

/// Creates a voice from `sample` over gRPC, lists it, then deletes it.
pub(crate) async fn verify_grpc_voice_creation(server: &ServerInstance, sample: &Path) {
    let mut client = SynthesisServiceClient::connect(server.grpc.clone())
        .await
        .unwrap();
    let request = wire::CreateVoiceRequest {
        name: "Created over gRPC".into(),
        audio: tokio::fs::read(sample).await.unwrap(),
        language: "en-gb".into(),
        gender: "female".into(),
        reference_text: "An authorized test sample.".into(),
        ..Default::default()
    };
    assert_eq!(
        client
            .create_voice(request.clone())
            .await
            .unwrap_err()
            .code(),
        tonic::Code::Unauthenticated
    );
    let unnamed = wire::CreateVoiceRequest {
        name: String::new(),
        ..request.clone()
    };
    assert_eq!(
        client
            .create_voice(with_key(unnamed))
            .await
            .unwrap_err()
            .code(),
        tonic::Code::InvalidArgument
    );
    let created = client
        .create_voice(with_key(request))
        .await
        .unwrap()
        .into_inner();
    let voice = created.voice.unwrap();
    assert!(voice.id.starts_with("voice_"));
    assert_eq!(voice.name, "Created over gRPC");
    assert_eq!(voice.language, "en-gb");
    assert_eq!(voice.gender, "female");
    assert!(voice.is_cloned);
    assert!(created.created_at > 0);
    let listed = client
        .list_voices(with_key(wire::ListVoicesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    assert!(listed.voices.iter().any(|listed| listed.id == voice.id));
    let deleted = client
        .delete_voice(with_key(wire::DeleteVoiceRequest {
            id: voice.id.clone(),
        }))
        .await
        .unwrap()
        .into_inner();
    assert!(deleted.deleted);
}
