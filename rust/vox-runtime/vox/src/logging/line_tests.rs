use super::*;
use crate::logging::capture::Captured;

fn capture(level: LevelFilter, format: Format, emit: impl FnOnce()) -> Vec<String> {
    let captured = Captured::start(Settings { level, format });
    emit();
    captured.lines()
}

fn after_timestamp(line: &str) -> &str {
    let (ts, rest) = line.split_at(19);
    assert_eq!(ts.as_bytes()[10], b'T', "{line}");
    assert!(
        ts.bytes().filter(u8::is_ascii_digit).count() == 14,
        "{line}"
    );
    rest
}

#[test]
fn plain_lines_match_python_layout_and_carry_the_span_request_id() {
    let lines = capture(LevelFilter::INFO, Format::Plain, || {
        tracing::info_span!("request", rid = "caller-7").in_scope(|| {
            tracing::info!(target: "vox.server.request", "GET /v1/models -> 200 (3 ms)");
        });
        tracing::warn!(target: "vox::http::voices", detail = 4, "outside a request");
    });
    assert_eq!(lines.len(), 2);
    assert_eq!(
        after_timestamp(&lines[0]),
        " INFO     vox.server.request [rid=caller-7] GET /v1/models -> 200 (3 ms)"
    );
    assert_eq!(
        after_timestamp(&lines[1]),
        " WARNING  vox.http.voices [rid=-] outside a request detail=4"
    );
}

#[test]
fn json_lines_keep_python_key_order() {
    let lines = capture(LevelFilter::INFO, Format::Json, || {
        tracing::info_span!("request", rid = "abc").in_scope(|| {
            tracing::error!(target: "vox::grpc", "quote \" here");
        });
    });
    assert_eq!(lines.len(), 1);
    assert!(lines[0].starts_with("{\"ts\":\""), "{}", lines[0]);
    assert!(
        lines[0].ends_with(
            "\"level\":\"ERROR\",\"logger\":\"vox.grpc\",\"message\":\"quote \\\" here\",\"rid\":\"abc\"}"
        ),
        "{}",
        lines[0]
    );
}

#[test]
fn color_lines_color_the_level_and_logger() {
    let lines = capture(LevelFilter::INFO, Format::Color, || {
        tracing::info!(target: "vox", "ready");
    });
    assert_eq!(
        after_timestamp(lines[0].strip_prefix("\x1b[32m").unwrap()),
        " INFO    \x1b[0m \x1b[36mvox\x1b[0m [rid=-] ready"
    );
}

#[test]
fn the_level_filters_vox_events_and_clamps_other_crates_to_warning() {
    let lines = capture(LevelFilter::WARN, Format::Plain, || {
        tracing::info_span!("request", rid = "kept").in_scope(|| {
            tracing::info!(target: "vox::http", "hidden");
            tracing::warn!(target: "vox::http", "shown");
        });
    });
    assert_eq!(lines.len(), 1);
    assert!(lines[0].ends_with("[rid=kept] shown"), "{}", lines[0]);

    let lines = capture(LevelFilter::DEBUG, Format::Plain, || {
        tracing::debug!(target: "vox_stt::live", "vox debug");
        tracing::info!(target: "hyper::proto", "third-party info");
        tracing::warn!(target: "hyper::proto", "third-party warning");
    });
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(lines[0].ends_with("vox debug"));
    assert!(lines[1].ends_with("third-party warning"));
}

#[test]
fn json_lines_redact_query_credentials_and_keep_event_fields_named_rid() {
    let lines = capture(LevelFilter::INFO, Format::Json, || {
        tracing::info_span!("request", rid = "outer").in_scope(|| {
            tracing::info!(target: "vox::http", rid = "field", "GET /x?api_key=secret");
        });
    });
    assert_eq!(lines.len(), 1);
    assert!(
        lines[0]
            .ends_with("\"message\":\"GET /x?api_key=[REDACTED] rid=field\",\"rid\":\"outer\"}"),
        "{}",
        lines[0]
    );
}
