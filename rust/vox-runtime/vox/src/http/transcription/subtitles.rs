//! WebVTT cues bounded by word timings, silent gaps and line length.

#[cfg(test)]
mod tests;

use std::fmt::Write;

use axum::http::StatusCode;
use vox_stt::{TranscriptSegment, TranscriptWord, SAMPLE_RATE};

use super::ApiError;
use crate::speech::sample_milliseconds;

const MAX_CUE_SECONDS: u64 = 7;
const MAX_LINE_CHARS: usize = 42;
const MAX_CUE_LINES: usize = 2;
const MAX_SILENT_GAP_MS: u64 = 1000;
const SAMPLES_PER_MS: u64 = SAMPLE_RATE as u64 / 1000;
const MAX_CUE_SAMPLES: u64 = MAX_CUE_SECONDS * SAMPLE_RATE as u64;
const MAX_SILENT_GAP_SAMPLES: u64 = MAX_SILENT_GAP_MS * SAMPLES_PER_MS;

/// Renders retained recording words as WebVTT across recognition seams.
/// Returns HTTP 500 for a nonempty segment without word timings or a cue
/// whose bounds cannot express a positive duration in whole milliseconds.
pub(super) fn render_transcript(segments: &[TranscriptSegment]) -> Result<String, ApiError> {
    let spoken = segments.iter().filter(|s| !s.text.trim().is_empty());
    if spoken
        .clone()
        .any(|segment| segment.words.iter().all(|word| word.text.trim().is_empty()))
    {
        return Err(ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "WebVTT requires word timings",
        ));
    }
    let mut output = String::from("WEBVTT\n\n");
    let mut cue: Option<Cue> = None;
    for word in spoken.flat_map(|segment| &segment.words) {
        let text = cue_text(&word.text);
        if text.is_empty() {
            continue;
        }
        let width = text.chars().count();
        if let Some(current) = &mut cue {
            if !current.needs_break(word, width) {
                current.append(word, &text, width);
                continue;
            }
            current.write_to(&mut output)?;
        }
        cue = Some(Cue::new(word, text, width));
    }
    if let Some(last) = cue {
        last.write_to(&mut output)?;
    }
    Ok(output)
}

/// Normalizes whitespace and timing arrows before measuring displayed cue text.
fn cue_text(input: &str) -> String {
    let mut text = String::new();
    for token in input.split_whitespace() {
        if !text.is_empty() {
            text.push(' ');
        }
        for ch in token.chars() {
            if ch == '>' && text.ends_with("--") {
                text.truncate(text.trim_end_matches('-').len());
                text.push('-');
            }
            text.push(ch);
        }
    }
    text
}

/// Escapes WebVTT markup at output so each entity occupies one displayed scalar.
fn write_cue_text(output: &mut String, text: &str) {
    for ch in text.chars() {
        match ch {
            '&' => output.push_str("&amp;"),
            '<' => output.push_str("&lt;"),
            '>' if !output.ends_with('-') => output.push_str("&gt;"),
            _ => output.push(ch),
        }
    }
}

struct Cue {
    start: u64,
    end: u64,
    lines: usize,
    line_chars: usize,
    text: String,
}

impl Cue {
    fn new(word: &TranscriptWord, text: String, width: usize) -> Self {
        Self {
            start: word.start_sample,
            end: word.end_sample,
            lines: 1,
            line_chars: width,
            text,
        }
    }

    fn wraps(&self, width: usize) -> bool {
        self.line_chars + 1 + width > MAX_LINE_CHARS
    }

    fn needs_break(&self, word: &TranscriptWord, width: usize) -> bool {
        let gap = word.start_sample.saturating_sub(self.end);
        let duration = word.end_sample.saturating_sub(self.start);
        gap > MAX_SILENT_GAP_SAMPLES
            || duration > MAX_CUE_SAMPLES
            || (self.lines == MAX_CUE_LINES && self.wraps(width))
    }

    fn append(&mut self, word: &TranscriptWord, text: &str, width: usize) {
        if self.wraps(width) {
            self.lines += 1;
            self.line_chars = 0;
            self.text.push('\n');
        } else {
            self.line_chars += 1;
            self.text.push(' ');
        }
        self.line_chars += width;
        self.text.push_str(text);
        self.end = word.end_sample;
    }

    fn write_to(&self, output: &mut String) -> Result<(), ApiError> {
        let start = sample_milliseconds(self.start);
        let end = sample_milliseconds(self.end);
        if end <= start {
            return Err(ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "WebVTT requires a positive cue duration",
            ));
        }
        writeln!(output, "{} --> {}", timestamp(start), timestamp(end))
            .expect("writing to a String cannot fail");
        write_cue_text(output, &self.text);
        output.push_str("\n\n");
        Ok(())
    }
}

fn timestamp(ms: i32) -> String {
    let seconds = ms / 1000;
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        seconds / 3600,
        seconds / 60 % 60,
        seconds % 60,
        ms % 1000
    )
}
