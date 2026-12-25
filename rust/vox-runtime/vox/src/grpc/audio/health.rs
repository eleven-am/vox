//! The gRPC `HealthService`: server health and the loaded models.

use std::sync::Arc;

use tonic::{Request, Response, Status};

use crate::{
    access::Access,
    grpc::wire::{
        self,
        health_service_server::{HealthService, HealthServiceServer},
    },
    system, Vox,
};

/// The health service, which answers without a credential and reports ISIS
/// keys that are not loaded.
pub(in crate::grpc) fn health_service(
    vox: Arc<Vox>,
    access: Access,
) -> HealthServiceServer<Health> {
    HealthServiceServer::new(Health { vox, access })
}

/// Answers health checks and lists the resident models.
pub(in crate::grpc) struct Health {
    vox: Arc<Vox>,
    access: Access,
}

#[tonic::async_trait]
impl HealthService for Health {
    async fn health(
        &self,
        _request: Request<wire::HealthRequest>,
    ) -> Result<Response<wire::HealthResponse>, Status> {
        let health = system::health(self.access.keys().await);
        Ok(Response::new(wire::HealthResponse {
            status: health.status.into(),
            detail: health.detail.map(str::to_owned),
        }))
    }

    async fn list_loaded(
        &self,
        _request: Request<wire::ListLoadedRequest>,
    ) -> Result<Response<wire::ListLoadedResponse>, Status> {
        let models = self
            .vox
            .loaded_models()
            .models
            .into_iter()
            .map(|model| wire::LoadedModel {
                name: model.name.into(),
                tag: model.tag.into(),
                r#type: model.kind.into(),
                device: model.device.into(),
                vram_bytes: model
                    .vram_bytes
                    .and_then(|value| i64::try_from(value).ok())
                    .unwrap_or_default(),
                loaded_at: model.loaded_at,
                last_used: model.last_used,
                ref_count: i32::try_from(model.ref_count).unwrap_or(i32::MAX),
            })
            .collect();
        Ok(Response::new(wire::ListLoadedResponse { models }))
    }
}
