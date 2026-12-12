use std::sync::Arc;

use tokio_stream::Iter;
use tonic::{Request, Response, Status};

use super::{authenticate, wire};
use crate::Vox;
use wire::model_service_server::{ModelService, ModelServiceServer};

pub(super) fn service(vox: Arc<Vox>, key: Option<String>) -> ModelServiceServer<Service> {
    ModelServiceServer::new(Service { vox, key })
}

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
        let error = if request.name.trim().is_empty() {
            "Model name is required"
        } else {
            "This server uses bundled models and cannot pull models"
        };
        Ok(Response::new(tokio_stream::iter(std::iter::once(Ok(
            wire::PullProgress {
                status: "error".into(),
                error: error.into(),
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
                r#type: model.kind.into(),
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
        if !self
            .vox
            .models()
            .any(|model| model.name == crate::models::canonical_name(&request.name))
        {
            return Err(Status::not_found("Model is not installed"));
        }
        Err(Status::unimplemented(
            "Bundled model manifests are not served",
        ))
    }

    async fn delete(
        &self,
        request: Request<wire::DeleteRequest>,
    ) -> Result<Response<wire::DeleteResponse>, Status> {
        let request = self.authorized(request)?;
        if !self
            .vox
            .models()
            .any(|model| model.name == crate::models::canonical_name(&request.name))
        {
            return Err(Status::not_found("Model is not installed"));
        }
        Err(Status::failed_precondition(
            "Bundled models cannot be deleted",
        ))
    }
}
