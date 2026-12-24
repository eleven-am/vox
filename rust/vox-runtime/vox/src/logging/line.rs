//! The subscriber layer that writes one line per event, carrying the request
//! ID recorded on the nearest enclosing span with a `rid` field.

use std::{
    fmt::{self, Write as _},
    io::Write,
    sync::Mutex,
};

use serde::Serialize;
use time::OffsetDateTime;
use tracing::{
    field::{Field, Visit},
    level_filters::LevelFilter,
    span, Event, Level, Metadata, Subscriber,
};
use tracing_subscriber::{layer::Context, registry::LookupSpan, Layer};

use super::{redact::redact_query_credentials, Format, Settings};

const NO_REQUEST: &str = "-";
const RESET: &str = "\x1b[0m";
const CYAN: &str = "\x1b[36m";

/// Writes formatted events to `output`, one line each.
pub(super) struct Lines<W> {
    settings: Settings,
    output: Mutex<W>,
}

struct RequestId(String);

impl<W> Lines<W> {
    /// Lines rendered with `settings`, written to `output`.
    pub(super) fn new(settings: Settings, output: W) -> Self {
        Self {
            settings,
            output: Mutex::new(output),
        }
    }

    fn threshold(&self, target: &str) -> LevelFilter {
        if is_vox(target) {
            self.settings.level
        } else {
            self.settings.level.min(LevelFilter::WARN)
        }
    }
}

impl<S, W> Layer<S> for Lines<W>
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    W: Write + Send + 'static,
{
    fn enabled(&self, metadata: &Metadata<'_>, _: Context<'_, S>) -> bool {
        if metadata.is_span() {
            return is_vox(metadata.target());
        }
        *metadata.level() <= self.threshold(metadata.target())
    }

    fn on_new_span(
        &self,
        attributes: &span::Attributes<'_>,
        id: &span::Id,
        context: Context<'_, S>,
    ) {
        let mut rid = SpanRequestId::default();
        attributes.record(&mut rid);
        if let (Some(rid), Some(span)) = (rid.0, context.span(id)) {
            span.extensions_mut().insert(RequestId(rid));
        }
    }

    fn on_event(&self, event: &Event<'_>, context: Context<'_, S>) {
        let rid = context
            .event_scope(event)
            .and_then(|mut scope| {
                scope.find_map(|span| span.extensions().get::<RequestId>().map(|id| id.0.clone()))
            })
            .unwrap_or_else(|| NO_REQUEST.to_owned());
        let mut text = EventText::default();
        event.record(&mut text);
        let metadata = event.metadata();
        let line = render(
            self.settings.format,
            &Record {
                ts: timestamp(OffsetDateTime::now_utc()),
                level: level_name(*metadata.level()),
                logger: metadata.target().replace("::", "."),
                message: text.message + &text.fields,
                rid,
            },
        );
        let line = redact_query_credentials(&line);
        if let Ok(mut output) = self.output.lock() {
            let _ = output.write_all(line.as_bytes());
        }
    }
}

#[derive(Serialize)]
struct Record {
    ts: String,
    level: &'static str,
    logger: String,
    message: String,
    rid: String,
}

#[derive(Default)]
struct SpanRequestId(Option<String>);

impl Visit for SpanRequestId {
    fn record_str(&mut self, field: &Field, value: &str) {
        self.record_debug(field, &format_args!("{value}"));
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        if field.name() == "rid" {
            self.0 = Some(format!("{value:?}"));
        }
    }
}

#[derive(Default)]
struct EventText {
    message: String,
    fields: String,
}

impl Visit for EventText {
    fn record_str(&mut self, field: &Field, value: &str) {
        self.record_debug(field, &format_args!("{value}"));
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        if field.name() == "message" {
            self.message = format!("{value:?}");
        } else {
            let _ = write!(self.fields, " {}={value:?}", field.name());
        }
    }
}

fn is_vox(target: &str) -> bool {
    let root = target.split([':', '.']).next().unwrap_or_default();
    root == "vox" || root.starts_with("vox_")
}

fn level_name(level: Level) -> &'static str {
    match level {
        Level::TRACE => "TRACE",
        Level::DEBUG => "DEBUG",
        Level::INFO => "INFO",
        Level::WARN => "WARNING",
        Level::ERROR => "ERROR",
    }
}

fn level_color(level: &str) -> &'static str {
    match level {
        "WARNING" => "\x1b[33m",
        "ERROR" => "\x1b[31m",
        "INFO" => "\x1b[32m",
        _ => "\x1b[37m",
    }
}

fn timestamp(now: OffsetDateTime) -> String {
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}",
        now.year(),
        u8::from(now.month()),
        now.day(),
        now.hour(),
        now.minute(),
        now.second()
    )
}

fn render(format: Format, record: &Record) -> String {
    let Record {
        ts,
        level,
        logger,
        message,
        rid,
    } = record;
    match format {
        Format::Plain => format!("{ts} {level:<8} {logger} [rid={rid}] {message}\n"),
        Format::Color => format!(
            "{}{ts} {level:<8}{RESET} {CYAN}{logger}{RESET} [rid={rid}] {message}\n",
            level_color(level)
        ),
        Format::Json => serde_json::to_string(record).map_or_else(
            |error| format!("{{\"message\":\"unserializable log record: {error}\"}}\n"),
            |json| json + "\n",
        ),
    }
}

#[cfg(test)]
#[path = "line_tests.rs"]
mod tests;
