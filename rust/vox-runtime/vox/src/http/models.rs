use axum::{
    extract::{rejection::JsonRejection, DefaultBodyLimit, Path, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};

use super::{ApiError, App};
use crate::{
    models::{self, Model},
    system,
};

pub(super) fn routes() -> Router<App> {
    model_routes().merge(system_routes())
}

fn model_routes() -> Router<App> {
    Router::new()
        .route("/v1/models", get(list))
        .route(
            "/v1/models/pull",
            post(pull).layer(DefaultBodyLimit::max(4096)),
        )
        .route("/v1/models/loaded", get(loaded))
        .route("/v1/models/unload_idle", post(unload_idle))
        .route("/v1/models/{*name}", get(show).delete(remove).post(trim))
}

fn system_routes() -> Router<App> {
    Router::new().route("/v1/system/memory", get(memory)).route(
        "/v1/system/trim",
        post(trim_idle).layer(DefaultBodyLimit::max(4096)),
    )
}

#[derive(Serialize)]
struct Models {
    models: Vec<Model>,
}

async fn list(State(app): State<App>) -> Json<Models> {
    Json(Models {
        models: app.vox.models().collect(),
    })
}

#[derive(Deserialize)]
struct PullRequest {
    name: String,
}

async fn pull(request: Result<Json<PullRequest>, JsonRejection>) -> Result<Response, ApiError> {
    let Json(req) = request.map_err(|_| ApiError::invalid("Expected a JSON model name"))?;
    let progress = models::reject_bundled_pull(&req.name);
    let mut line = serde_json::to_string(&progress).map_err(|_| {
        ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Could not serialize model progress",
        )
    })?;
    line.push('\n');
    Ok(([(header::CONTENT_TYPE, "application/x-ndjson")], line).into_response())
}

async fn show(State(app): State<App>, Path(name): Path<String>) -> Result<Response, ApiError> {
    let detail = app
        .vox
        .model_detail(&name)
        .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, "Model is not installed"))?;
    Ok(Json(detail).into_response())
}

async fn remove(State(app): State<App>, Path(name): Path<String>) -> ApiError {
    if app.vox.bundled_model(&name).is_none() {
        return ApiError::new(StatusCode::NOT_FOUND, "Model is not installed");
    }
    ApiError::new(StatusCode::CONFLICT, "Bundled models cannot be deleted")
}

async fn loaded(State(app): State<App>) -> Json<system::LoadedModels> {
    Json(app.vox.loaded_models())
}

async fn memory(State(app): State<App>) -> Json<system::MemoryStatus> {
    Json(app.vox.memory_status().await)
}

#[derive(Deserialize)]
struct TrimIdleBody {
    #[serde(default, rename = "min_idle_seconds")]
    _min_idle_seconds: i64,
}

async fn trim_idle(
    State(app): State<App>,
    request: Result<Json<TrimIdleBody>, JsonRejection>,
) -> Result<Json<system::TrimmedModels>, ApiError> {
    let Json(_) = request.map_err(|error| {
        if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
            ApiError::too_large()
        } else {
            ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Expected JSON with an integer min_idle_seconds",
            )
        }
    })?;
    Ok(Json(app.vox.trim_idle_models().await))
}

async fn unload_idle(State(app): State<App>) -> Result<Json<system::UnloadedModels>, ApiError> {
    Ok(Json(app.vox.unload_idle_models().await?))
}

async fn trim(
    State(app): State<App>,
    Path(name): Path<String>,
) -> Result<Json<system::TrimmedModel>, ApiError> {
    let Some(name) = name.strip_suffix("/trim") else {
        return Err(ApiError::new(
            StatusCode::METHOD_NOT_ALLOWED,
            "Method not allowed",
        ));
    };
    Ok(Json(app.vox.trim_model(name)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::{to_bytes, Body},
        http::Request,
    };
    use tower::Service;

    #[test]
    fn bundled_routes_register_without_path_conflicts() {
        let _router = routes();
    }

    #[tokio::test]
    async fn bundled_pull_has_an_ndjson_terminal_error_and_no_install_side_effect() {
        let mut service = Router::new()
            .route("/v1/models/pull", post(pull))
            .into_service::<Body>();
        let response = service
            .call(
                Request::post("/v1/models/pull")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"name":"kokoro","variant":"onnx"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/x-ndjson"
        );
        let body = to_bytes(response.into_body(), 4096).await.unwrap();
        assert_eq!(body.as_ref(), b"{\"status\":\"error\",\"error\":\"This server uses bundled models and cannot pull models\"}\n");
    }
}
