//! The HTTP access log and log redaction, checked in their own process with
//! one global subscriber because tracing caches callsite interest
//! process-wide.

use std::{future, io::Read, sync::OnceLock, time::Duration};

use axum::{body::Body, http::Request, routing::get, Router};
use tempfile::NamedTempFile;
use tower::ServiceExt;
use tracing::level_filters::LevelFilter;
use vox::logging::{Format, Settings};

fn log_file() -> &'static NamedTempFile {
    static LOG: OnceLock<NamedTempFile> = OnceLock::new();
    LOG.get_or_init(|| {
        let file = NamedTempFile::new().unwrap();
        let settings = Settings {
            level: LevelFilter::INFO,
            format: Format::Plain,
        };
        let output = file.reopen().unwrap();
        tracing::subscriber::set_global_default(vox::logging::subscriber(settings, output))
            .unwrap();
        file
    })
}

fn lines_for(rid: &str) -> Vec<String> {
    let mut output = String::new();
    log_file()
        .reopen()
        .unwrap()
        .read_to_string(&mut output)
        .unwrap();
    output
        .lines()
        .filter(|line| line.contains(&format!("[rid={rid}]")))
        .map(str::to_owned)
        .collect()
}

fn service() -> Router {
    let routes = Router::new()
        .route("/ok", get(|| async { "ok" }))
        .route("/health", get(|| async { "ok" }))
        .route("/panics", get(panicking_handler))
        .route("/waits", get(future::pending::<&'static str>));
    vox::http::with_request_policy(routes, "").unwrap()
}

async fn panicking_handler() -> &'static str {
    panic!("handler failed")
}

fn request(path: &str, rid: &str) -> Request<Body> {
    Request::builder()
        .uri(path)
        .header("x-request-id", rid)
        .header("authorization", "Bearer secret-header")
        .header("x-isis-assertion", "secret-header")
        .body(Body::empty())
        .unwrap()
}

#[tokio::test]
async fn completed_requests_log_one_line_without_probes_queries_or_credentials() {
    log_file();
    for path in ["/ok?ticket=secret-query", "/health", "/missing"] {
        service().oneshot(request(path, "completed")).await.unwrap();
    }
    let lines = lines_for("completed");
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(lines[0].contains(" INFO     vox.server.request [rid=completed] GET /ok -> 200 ("));
    assert!(lines[1].contains(" GET /missing -> 404 ("));
    assert!(lines
        .iter()
        .all(|line| line.ends_with(" ms)") && !line.contains("secret")));
}

#[tokio::test]
async fn a_panicking_handler_logs_the_failure_and_a_500() {
    log_file();
    let outcome = tokio::spawn(service().oneshot(request("/panics", "panicked"))).await;
    assert!(outcome.unwrap_err().is_panic());
    let lines = lines_for("panicked");
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(
        lines[0].contains(" ERROR    vox.server.request [rid=panicked] GET /panics failed after ")
    );
    assert!(lines[1].contains(" INFO     vox.server.request [rid=panicked] GET /panics -> 500 ("));
}

#[tokio::test]
async fn a_cancelled_request_logs_a_500_like_python() {
    log_file();
    let call = tokio::spawn(service().oneshot(request("/waits", "cancelled")));
    tokio::time::sleep(Duration::from_millis(50)).await;
    call.abort();
    assert!(call.await.unwrap_err().is_cancelled());
    let lines = lines_for("cancelled");
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains(" INFO     vox.server.request [rid=cancelled] GET /waits -> 500 ("));
}

#[tokio::test]
async fn credentials_in_query_strings_are_redacted_from_every_line() {
    log_file();
    tracing::info_span!(target: "vox::test", "request", rid = "redacted").in_scope(|| {
        tracing::warn!(
            target: "vox::http",
            "fetching https://host/x?ticket=one&keep=yes&ACCESS_TOKEN=two&media%5Ftoken=three#frag"
        );
    });
    let lines = lines_for("redacted");
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(
        lines[0].ends_with(
            "https://host/x?ticket=[REDACTED]&keep=yes&ACCESS_TOKEN=[REDACTED]&media%5Ftoken=[REDACTED]#frag"
        ),
        "{}",
        lines[0]
    );
}
