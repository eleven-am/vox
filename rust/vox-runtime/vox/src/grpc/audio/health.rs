//! The gRPC `HealthService`: server health and the loaded models.

use std::sync::Arc;

use tonic::{Request, Response, Status};

use crate::{
    grpc::{
        authenticate,
        wire::{
            self,
            health_service_server::{HealthService, HealthServiceServer},
        },
    },
    system, Vox,
};

/// The health service, requiring `key` when set.
pub(in crate::grpc) fn health_service(
    vox: Arc<Vox>,
    key: Option<String>,
) -> HealthServiceServer<Health> {
    HealthServiceServer::new(Health { vox, key })
}

/// Answers health checks and lists the resident models.
pub(in crate::grpc) struct Health {
    vox: Arc<Vox>,
    key: Option<String>,
}

#[tonic::async_trait]
impl HealthService for Health {
    async fn health(
        &self,
        request: Request<wire::HealthRequest>,
    ) -> Result<Response<wire::HealthResponse>, Status> {
        authenticate(request.metadata(), self.key.as_deref())?;
        Ok(Response::new(wire::HealthResponse {
            status: system::health().status.into(),
        }))
    }

    async fn list_loaded(
        &self,
        request: Request<wire::ListLoadedRequest>,
    ) -> Result<Response<wire::ListLoadedResponse>, Status> {
        authenticate(request.metadata(), self.key.as_deref())?;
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
