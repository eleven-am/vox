//! Liveness and readiness probes.

use axum::{extract::State, http::StatusCode, response::IntoResponse, routing::get, Json, Router};

use super::App;
use crate::system;

/// The open `/health`, `/healthz`, `/v1/health` and `/readyz`
/// routes.
pub(super) fn routes() -> Router<App> {
    Router::new()
        .route("/health", get(health))
        .route("/healthz", get(health))
        .route("/v1/health", get(health))
        .route("/readyz", get(readiness))
}

async fn health(State(app): State<App>) -> Json<system::Health> {
    Json(system::health(app.access.keys().await))
}

async fn readiness(State(app): State<App>) -> impl IntoResponse {
    let readiness =
        system::Readiness::from_engines(app.vox.stt.is_ready(), app.vox.kokoro().is_ready());
    let status = if readiness.unhealthy_models.is_empty() {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (status, Json(readiness))
}
