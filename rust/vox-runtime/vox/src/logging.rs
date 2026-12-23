//! Process-wide log output, configured like Python Vox's `logging_config`.
//!
//! `VOX_LOG_LEVEL` accepts `DEBUG`, `INFO`, `WARNING`, `ERROR` (also `WARN`,
//! `CRITICAL`, `FATAL`, `NOTSET` and Python's numeric levels) and defaults to
//! `INFO`. `VOX_LOG_FORMAT` accepts `auto`, `plain`, `color` and `json`;
//! `auto` picks `color` when stdout is a terminal and `plain` otherwise. As in
//! Python, unrecognized values fall back to the defaults instead of failing.
//! Lines go to stdout, crates outside Vox are clamped to `WARNING`, and the
//! values of credential query parameters are redacted from every line.

#[cfg(test)]
pub(crate) mod capture;
mod line;
mod redact;

use std::{
    env,
    io::{self, IsTerminal, Write},
};

use tracing::{level_filters::LevelFilter, Subscriber};
use tracing_subscriber::{layer::SubscriberExt, Registry};

/// How each log line is rendered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// `ts LEVEL logger [rid=...] message`, matching Python's default format.
    Plain,
    /// The plain layout with ANSI colors on the level and logger name.
    Color,
    /// One JSON object per line with `ts`, `level`, `logger`, `message` and `rid`.
    Json,
}

/// The resolved log level and line format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    /// The most verbose level emitted for Vox's own events.
    pub level: LevelFilter,
    /// The line layout.
    pub format: Format,
}

impl Settings {
    /// Reads `VOX_LOG_LEVEL` and `VOX_LOG_FORMAT`, resolving `auto` against
    /// whether stdout is a terminal.
    pub fn from_env() -> Self {
        Self::parse(
            env::var("VOX_LOG_LEVEL").ok().as_deref(),
            env::var("VOX_LOG_FORMAT").ok().as_deref(),
            io::stdout().is_terminal(),
        )
    }

    /// Resolves raw setting values the way Python Vox does: missing or
    /// unrecognized values become `INFO` and `auto`.
    pub fn parse(level: Option<&str>, format: Option<&str>, terminal: bool) -> Self {
        Self {
            level: parse_level(level),
            format: parse_format(format, terminal),
        }
    }
}

/// Installs [`subscriber`] writing to stdout with [`Settings::from_env`] as
/// the process-wide default. Fails if a global subscriber is already set.
pub fn init() -> Result<(), tracing::subscriber::SetGlobalDefaultError> {
    tracing::subscriber::set_global_default(subscriber(Settings::from_env(), io::stdout()))
}

/// A subscriber that writes one line per enabled event to `output` in the
/// configured format, tagged with the `rid` of the nearest enclosing span.
pub fn subscriber(
    settings: Settings,
    output: impl Write + Send + 'static,
) -> impl Subscriber + Send + Sync + 'static {
    Registry::default().with(line::Lines::new(settings, output))
}

fn parse_level(raw: Option<&str>) -> LevelFilter {
    let Some(candidate) = raw.map(str::trim).filter(|value| !value.is_empty()) else {
        return LevelFilter::INFO;
    };
    if candidate.bytes().all(|byte| byte.is_ascii_digit()) {
        return candidate
            .parse()
            .map_or(LevelFilter::OFF, python_level_threshold);
    }
    match candidate.to_ascii_uppercase().as_str() {
        "CRITICAL" | "FATAL" => python_level_threshold(50),
        "ERROR" => python_level_threshold(40),
        "WARNING" | "WARN" => python_level_threshold(30),
        "DEBUG" => python_level_threshold(10),
        "NOTSET" => python_level_threshold(0),
        _ => LevelFilter::INFO,
    }
}

fn python_level_threshold(level: u64) -> LevelFilter {
    match level {
        0..=10 => LevelFilter::DEBUG,
        11..=20 => LevelFilter::INFO,
        21..=30 => LevelFilter::WARN,
        31..=40 => LevelFilter::ERROR,
        _ => LevelFilter::OFF,
    }
}

fn parse_format(raw: Option<&str>, terminal: bool) -> Format {
    match raw
        .map(|value| value.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("plain") => Format::Plain,
        Some("color") => Format::Color,
        Some("json") => Format::Json,
        _ if terminal => Format::Color,
        _ => Format::Plain,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn level(raw: &str) -> LevelFilter {
        Settings::parse(Some(raw), None, false).level
    }

    #[test]
    fn levels_accept_python_names_and_numbers_and_default_to_info() {
        assert_eq!(Settings::parse(None, None, false).level, LevelFilter::INFO);
        assert_eq!(level(""), LevelFilter::INFO);
        assert_eq!(level(" debug "), LevelFilter::DEBUG);
        assert_eq!(level("INFO"), LevelFilter::INFO);
        assert_eq!(level("WARNING"), LevelFilter::WARN);
        assert_eq!(level("warn"), LevelFilter::WARN);
        assert_eq!(level("ERROR"), LevelFilter::ERROR);
        assert_eq!(level("CRITICAL"), LevelFilter::OFF);
        assert_eq!(level("10"), LevelFilter::DEBUG);
        assert_eq!(level("30"), LevelFilter::WARN);
        assert_eq!(level("35"), LevelFilter::ERROR);
        assert_eq!(level("99999999999999999999999"), LevelFilter::OFF);
    }

    #[test]
    fn unrecognized_levels_fall_back_to_info_like_python() {
        assert_eq!(level("TRACE"), LevelFilter::INFO);
        assert_eq!(level("loud"), LevelFilter::INFO);
        assert_eq!(level("-5"), LevelFilter::INFO);
    }

    #[test]
    fn formats_resolve_auto_against_the_terminal_and_fall_back_to_auto() {
        assert_eq!(parse_format(Some("PLAIN"), true), Format::Plain);
        assert_eq!(parse_format(Some(" color "), false), Format::Color);
        assert_eq!(parse_format(Some("json"), true), Format::Json);
        assert_eq!(parse_format(None, true), Format::Color);
        assert_eq!(parse_format(None, false), Format::Plain);
        assert_eq!(parse_format(Some("auto"), false), Format::Plain);
        assert_eq!(parse_format(Some("xml"), true), Format::Color);
        assert_eq!(parse_format(Some("xml"), false), Format::Plain);
    }
}
