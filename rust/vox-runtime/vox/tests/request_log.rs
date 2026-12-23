//! The HTTP access log, checked in its own process because tracing caches
//! callsite interest process-wide.

use std::{
    io::{self, Write},
    sync::{Arc, Mutex},
};

use axum::{body::Body, http::Request, routing::get, Router};
use tower::ServiceExt;
use tracing::level_filters::LevelFilter;
use vox::logging::{Format, Settings};

#[derive(Clone, Default)]
struct Buffer(Arc<Mutex<Vec<u8>>>);

impl Write for Buffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn completed_requests_log_one_line_without_probes_queries_or_credentials() {
    let buffer = Buffer::default();
    let settings = Settings {
        level: LevelFilter::INFO,
        format: Format::Plain,
    };
    tracing::subscriber::set_global_default(vox::logging::subscriber(settings, buffer.clone()))
        .unwrap();
    let routes = Router::new()
        .route("/ok", get(|| async { "ok" }))
        .route("/health", get(|| async { "ok" }));
    let service = vox::http::with_request_policy(routes, "").unwrap();
    for path in ["/ok?api_key=secret-query", "/health", "/missing"] {
        let request = Request::builder()
            .uri(path)
            .header("x-request-id", "caller-9")
            .header("authorization", "Bearer secret-header")
            .header("x-api-key", "secret-header")
            .body(Body::empty())
            .unwrap();
        service.clone().oneshot(request).await.unwrap();
    }
    let output = String::from_utf8(buffer.0.lock().unwrap().clone()).unwrap();
    let lines: Vec<&str> = output.lines().collect();
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(lines[0].contains(" INFO     vox.server.request [rid=caller-9] GET /ok -> 200 ("));
    assert!(lines[1].contains(" [rid=caller-9] GET /missing -> 404 ("));
    assert!(lines
        .iter()
        .all(|line| line.ends_with(" ms)") && !line.contains("secret")));
}
