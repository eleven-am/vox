//! Liveness and readiness probes.

use axum::{extract::State, http::StatusCode, response::IntoResponse, routing::get, Json, Router};

use super::App;
use crate::{access::Access, system};

/// The open `/health`, `/healthz`, `/v1/health` and `/readyz`
/// routes.
pub(super) fn routes() -> Router<App> {
    Router::new()
        .route("/health", get(health))
        .route("/healthz", get(health))
        .route("/v1/health", get(health))
        .route("/readyz", get(readiness))
}

async fn health(State(access): State<Access>) -> Json<system::Health> {
    Json(system::health(access.keys().await))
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

#[cfg(test)]
mod tests {
    use axum::{
        body::{to_bytes, Body},
        http::Request,
    };
    use tower::ServiceExt;

    use super::*;
    use crate::access::testing::FakeIsis;

    async fn body_of(access: Access, path: &str) -> serde_json::Value {
        let app = Router::new()
            .route("/health", get(health))
            .route("/v1/health", get(health))
            .with_state(access);
        let response = app
            .oneshot(Request::get(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        serde_json::from_slice(&to_bytes(response.into_body(), 1024).await.unwrap()).unwrap()
    }

    #[tokio::test]
    async fn health_is_ok_and_says_when_the_isis_keys_are_not_loaded() {
        let isis = FakeIsis::new().await;
        let loaded = serde_json::json!({"status":"ok"});
        assert_eq!(body_of(isis.access.clone(), "/health").await, loaded);
        assert_eq!(body_of(Access::open(), "/v1/health").await, loaded);
        let unloaded = serde_json::json!({"status":"ok","detail":"isis keys not loaded"});
        assert_eq!(body_of(isis.unloaded(), "/health").await, unloaded);
    }
}
