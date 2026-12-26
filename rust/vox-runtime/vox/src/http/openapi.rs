//! The HTTP API's OpenAPI document.

use axum::{http::header, routing::get, Router};

use super::App;

const DOCUMENT: &str = include_str!("openapi.json");

/// The route serving the bundled OpenAPI document at `/openapi.json`.
pub(super) fn routes() -> Router<App> {
    Router::new().route("/openapi.json", get(schema))
}

async fn schema() -> ([(header::HeaderName, &'static str); 1], &'static str) {
    ([(header::CONTENT_TYPE, "application/json")], DOCUMENT)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::{to_bytes, Body},
        http::{Request, StatusCode},
    };
    use serde_json::Value;
    use tower::Service;

    #[tokio::test]
    async fn schema_is_served_as_json() {
        let mut service = Router::new()
            .route("/openapi.json", get(schema))
            .into_service::<Body>();
        let request = Request::get("/openapi.json").body(Body::empty()).unwrap();
        let response = service.call(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::CONTENT_TYPE], "application/json");
        let bytes = to_bytes(response.into_body(), 128 * 1024).await.unwrap();
        let document: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(document["openapi"], "3.1.0");
        assert_eq!(document["info"]["title"], "Vox");
        assert_eq!(bytes.as_ref(), DOCUMENT.as_bytes());
    }

    #[test]
    fn documented_isis_scopes_match_http_admission() {
        use crate::access::{http_rule, Rule};

        let document: Value = serde_json::from_str(DOCUMENT).unwrap();
        for (path, entry) in document["paths"].as_object().unwrap() {
            for (method, operation) in entry.as_object().unwrap() {
                if method == "parameters" {
                    continue;
                }
                let method = method.to_uppercase().parse().unwrap();
                let pattern = match path.as_str() {
                    "/v1/models/{name}" | "/v1/models/{name}/trim" => "/v1/models/{*name}",
                    path => path,
                };
                match http_rule(&method, pattern).unwrap() {
                    Rule::Open => assert_eq!(operation["security"], serde_json::json!([])),
                    Rule::Requires(capability) => assert_eq!(
                        operation["x-isis-scopes"],
                        serde_json::json!(capability.scope_names().collect::<Vec<_>>()),
                        "{method} {path}",
                    ),
                }
            }
        }
    }

    #[test]
    fn document_describes_the_http_contract_and_separates_socket_protocols() {
        let document: Value = serde_json::from_str(DOCUMENT).unwrap();
        let paths = document["paths"].as_object().unwrap();
        let operations: std::collections::BTreeSet<_> = paths
            .iter()
            .flat_map(|(path, entry)| {
                entry
                    .as_object()
                    .unwrap()
                    .keys()
                    .filter(|key| *key != "parameters")
                    .map(move |method| (path.as_str(), method.as_str()))
            })
            .collect();
        assert_eq!(
            operations,
            std::collections::BTreeSet::from([
                ("/health", "get"),
                ("/healthz", "get"),
                ("/v1/health", "get"),
                ("/readyz", "get"),
                ("/v1/audio/transcriptions", "post"),
                ("/v1/audio/speech", "post"),
                ("/v1/audio/voices", "get"),
                ("/v1/audio/voices", "post"),
                ("/v1/audio/voices/{id}", "delete"),
                ("/v1/audio/voices/{id}/reference", "get"),
                ("/v1/models", "get"),
                ("/v1/models/{name}", "get"),
                ("/v1/models/{name}", "delete"),
                ("/v1/models/pull", "post"),
                ("/v1/models/loaded", "get"),
                ("/v1/models/unload_idle", "post"),
                ("/v1/models/{name}/trim", "post"),
                ("/v1/system/memory", "get"),
                ("/v1/system/trim", "post"),
                ("/v1/rtc/sessions", "post"),
            ])
        );
        for path in document["x-websocket-paths"].as_object().unwrap().keys() {
            assert!(!paths.contains_key(path));
        }
        assert!(document["x-websocket-paths"]["/v1/socket"]
            .as_str()
            .is_some_and(|description| description.contains("isis.socket.<token>")));
        assert_eq!(document["security"], serde_json::json!([{"isis": []}]));
        let schemes = document["components"]["securitySchemes"]
            .as_object()
            .unwrap();
        assert_eq!(schemes.keys().collect::<Vec<_>>(), ["isis"]);
        assert_eq!(paths["/readyz"]["get"]["security"], serde_json::json!([]));
        let recording = &paths["/v1/audio/transcriptions"]["post"];
        assert!(recording["requestBody"]["content"]["multipart/form-data"].is_object());
        let speech = &paths["/v1/audio/speech"]["post"]["responses"]["200"]["content"];
        for format in ["wav", "pcm", "mp3", "flac", "opus"] {
            let format = super::super::output::Format::parse(Some(format)).unwrap();
            assert!(speech[format.content_type()].is_object());
        }
        assert!(paths["/v1/models/{name}"]["delete"]["responses"]["200"].is_null());
    }
}
