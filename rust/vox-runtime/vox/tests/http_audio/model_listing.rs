//! Loaded-model and model-detail listings, which HTTP and gRPC must agree on.

use std::path::Path;

use vox::grpc::wire;
use vox::grpc::wire::health_service_client::HealthServiceClient;
use vox::grpc::wire::model_service_client::ModelServiceClient;

use crate::client_processes::curl;
use crate::grpc_audio::authenticated;
use crate::{credential_header, isis};

/// Checks that gRPC health is ok and lists both CUDA engines as loaded and
/// idle, and that HTTP's loaded models match gRPC's.
pub(crate) async fn verify_loaded_models(base_url: &str, grpc_url: &str) {
    let mut health = HealthServiceClient::connect(grpc_url.to_owned())
        .await
        .unwrap();
    let mut request = tonic::Request::new(wire::HealthRequest {});
    request
        .metadata_mut()
        .insert("x-isis-assertion", isis::assertion().parse().unwrap());
    assert_eq!(
        health.health(request).await.unwrap().into_inner().status,
        "ok"
    );
    let loaded = health
        .list_loaded(authenticated(wire::ListLoadedRequest {}))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        loaded
            .models
            .iter()
            .map(|model| model.name.as_str())
            .collect::<Vec<_>>(),
        ["parakeet-stt", "kokoro-tts"]
    );
    assert!(loaded.models.iter().all(|model| model.device == "cuda"
        && model.loaded_at > 0.0
        && model.last_used >= model.loaded_at
        && model.ref_count == 0));
    let loaded_url = format!("{base_url}/v1/models/loaded");
    let loaded_json: serde_json::Value =
        serde_json::from_slice(&curl(["-H", &credential_header(), &loaded_url]).await).unwrap();
    assert_eq!(
        loaded_json["models"].as_array().unwrap().len(),
        loaded.models.len()
    );
    for (http, grpc) in loaded_json["models"]
        .as_array()
        .unwrap()
        .iter()
        .zip(&loaded.models)
    {
        assert_eq!(http["name"], grpc.name);
        assert_eq!(http["tag"], grpc.tag);
        assert_eq!(http["type"], grpc.r#type);
        assert_eq!(http["ref_count"], grpc.ref_count);
    }
}

/// Checks that gRPC lists and shows Kokoro with layers matching the files in
/// `kokoro_assets`, that HTTP shows the same model, and that an unknown tag
/// is not found.
pub(crate) async fn verify_model_details(base_url: &str, grpc_url: &str, kokoro_assets: &Path) {
    let mut models = ModelServiceClient::connect(grpc_url.to_owned())
        .await
        .unwrap();
    let mut request = tonic::Request::new(wire::ListModelsRequest {});
    request
        .metadata_mut()
        .insert("x-isis-assertion", isis::assertion().parse().unwrap());
    let listed = models.list(request).await.unwrap().into_inner();
    let kokoro = listed
        .models
        .iter()
        .find(|model| model.name == "kokoro-tts:v1.0")
        .unwrap();
    let shown = models
        .show(authenticated(wire::ShowRequest {
            name: "kokoro".into(),
        }))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(shown.name, "kokoro");
    assert_eq!(shown.config["device"], "cuda");
    assert_eq!(shown.layers.len(), 3);
    assert!(kokoro.size_bytes > 0);
    assert_eq!(
        shown.layers.iter().map(|layer| layer.size).sum::<i64>(),
        kokoro.size_bytes
    );
    let model_url = format!("{base_url}/v1/models/kokoro");
    let body = curl(["-H", &credential_header(), &model_url]).await;
    let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(body["name"], shown.name);
    assert_eq!(body["config"], serde_json::to_value(&shown.config).unwrap());
    for (http, grpc) in body["layers"].as_array().unwrap().iter().zip(&shown.layers) {
        assert_eq!(http["filename"], grpc.filename);
        assert_eq!(http["digest"], grpc.digest);
        assert_eq!(http["media_type"], grpc.media_type);
        assert_eq!(http["size"], grpc.size);
        assert_eq!(
            grpc.size as u64,
            std::fs::metadata(kokoro_assets.join(&grpc.filename))
                .unwrap()
                .len()
        );
    }
    assert_eq!(body["layers"].as_array().unwrap().len(), shown.layers.len());
    let missing = models
        .show(authenticated(wire::ShowRequest {
            name: "kokoro:v2".into(),
        }))
        .await
        .unwrap_err();
    assert_eq!(missing.code(), tonic::Code::NotFound);
}
