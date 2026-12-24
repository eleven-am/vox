//! The gRPC `ModelService`: pulling and listing the bundled models.

use std::sync::Arc;

use tokio_stream::Iter;
use tonic::{Request, Response, Status};

use super::{authenticate, wire};
use crate::Vox;
use wire::model_service_server::{ModelService, ModelServiceServer};

/// The gRPC `ModelService` over `vox`, requiring `key` when set.
pub(super) fn service(vox: Arc<Vox>, key: Option<String>) -> ModelServiceServer<Service> {
    ModelServiceServer::new(Service { vox, key })
}

/// Answers model pulls and listings from the bundled catalog.
pub(super) struct Service {
    vox: Arc<Vox>,
    key: Option<String>,
}

impl Service {
    fn authorized<T>(&self, request: Request<T>) -> Result<T, Status> {
        authenticate(request.metadata(), self.key.as_deref())?;
        Ok(request.into_inner())
    }
}

#[tonic::async_trait]
impl ModelService for Service {
    type PullStream = Iter<std::iter::Once<Result<wire::PullProgress, Status>>>;

    async fn pull(
        &self,
        request: Request<wire::PullRequest>,
    ) -> Result<Response<Self::PullStream>, Status> {
        let request = self.authorized(request)?;
        self.vox
            .pull_status(&request.name)
            .map_err(super::model_selection_status)?;
        Ok(Response::new(tokio_stream::iter(std::iter::once(Ok(
            wire::PullProgress {
                status: crate::models::Completed::STATUS.into(),
                ..Default::default()
            },
        )))))
    }

    async fn list(
        &self,
        request: Request<wire::ListModelsRequest>,
    ) -> Result<Response<wire::ListModelsResponse>, Status> {
        self.authorized(request)?;
        let models = self
            .vox
            .models()
            .map(|model| wire::ModelInfo {
                name: model.name.into(),
                r#type: model.kind.as_str().into(),
                format: model.format.into(),
                architecture: model.architecture.into(),
                size_bytes: i64::try_from(model.size_bytes).unwrap_or(i64::MAX),
                description: model.description.into(),
            })
            .collect();
        Ok(Response::new(wire::ListModelsResponse { models }))
    }

    async fn show(
        &self,
        request: Request<wire::ShowRequest>,
    ) -> Result<Response<wire::ShowResponse>, Status> {
        let request = self.authorized(request)?;
        let detail = self
            .vox
            .model_detail(&request.name)
            .ok_or_else(|| Status::not_found("Model is not installed"))?;
        Ok(Response::new(wire::ShowResponse {
            name: detail.name.into(),
            config: detail
                .config
                .into_iter()
                .map(|(key, value)| (key.into(), value.into()))
                .collect(),
            layers: detail
                .layers
                .iter()
                .map(|layer| wire::LayerInfo {
                    media_type: layer.media_type.clone(),
                    digest: layer.digest.clone(),
                    size: i64::try_from(layer.size).unwrap_or(i64::MAX),
                    filename: layer.filename.into(),
                })
                .collect(),
        }))
    }

    async fn delete(
        &self,
        request: Request<wire::DeleteRequest>,
    ) -> Result<Response<wire::DeleteResponse>, Status> {
        let request = self.authorized(request)?;
        if self.vox.bundled_model(&request.name).is_none() {
            return Err(Status::not_found("Model is not installed"));
        }
        Err(Status::failed_precondition(
            "Bundled models cannot be deleted",
        ))
    }
}
