//! WebVTT cues bounded by word timings, silent gaps and line length.

#[cfg(test)]
mod tests;

use std::fmt::Write;

use axum::http::StatusCode;
use vox_stt::{TranscriptSegment, TranscriptWord, SAMPLE_RATE};

use super::ApiError;

const MAX_CUE_SECONDS: u64 = 7;
const MAX_LINE_CHARS: usize = 42;
const MAX_CUE_LINES: usize = 2;
const MAX_SILENT_GAP_MS: u64 = 1000;
const SAMPLES_PER_MS: u64 = SAMPLE_RATE as u64 / 1000;

/// Rejects unavailable token durations even if stitching produced word offsets.
pub(super) fn render_transcript(
    transcript: &crate::speech::DetailedTranscript,
) -> Result<String, ApiError> {
    if transcript.missing_word_durations {
        return Err(missing_timings());
    }
    render(&transcript.segments)
}

fn missing_timings() -> ApiError {
    ApiError::new(
        StatusCode::INTERNAL_SERVER_ERROR,
        "WebVTT requires word timings",
    )
}

fn render(segments: &[TranscriptSegment]) -> Result<String, ApiError> {
    let spoken = segments
        .iter()
        .filter(|segment| !segment.text.trim().is_empty());
    if spoken
        .clone()
        .any(|segment| segment.words.iter().all(|word| word.text.trim().is_empty()))
    {
        return Err(missing_timings());
    }
    let mut output = String::from("WEBVTT\n\n");
    let mut cue = Cue::default();
    for word in spoken.flat_map(|segment| &segment.words) {
        let text = word
            .text
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .replace("-->", "->");
        if text.is_empty() {
            continue;
        }
        let width = text.chars().count();
        if cue.needs_break(word, width) {
            cue.write_to(&mut output)?;
            cue = Cue::default();
        }
        cue.append(word, &text, width);
    }
    if !cue.text.is_empty() {
        cue.write_to(&mut output)?;
    }
    Ok(output)
}

#[derive(Default)]
struct Cue {
    start: u64,
    end: u64,
    lines: usize,
    line_chars: usize,
    text: String,
}

impl Cue {
    fn wraps(&self, width: usize) -> bool {
        self.line_chars + 1 + width > MAX_LINE_CHARS
    }

    fn needs_break(&self, word: &TranscriptWord, width: usize) -> bool {
        if self.text.is_empty() {
            return false;
        }
        let gap = word.start_sample.saturating_sub(self.end);
        let duration = word.end_sample.saturating_sub(self.start);
        gap > MAX_SILENT_GAP_MS * SAMPLES_PER_MS
            || duration > MAX_CUE_SECONDS * u64::from(SAMPLE_RATE)
            || (self.lines == MAX_CUE_LINES && self.wraps(width))
    }

    fn append(&mut self, word: &TranscriptWord, text: &str, width: usize) {
        if self.text.is_empty() {
            self.start = word.start_sample;
            self.lines = 1;
        } else if self.wraps(width) {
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
        let start = milliseconds(self.start);
        let end = milliseconds(self.end);
        if end <= start {
            return Err(ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "WebVTT requires a positive cue duration",
            ));
        }
        let text = self
            .text
            .replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
            .replace("-&gt;", "->")
            .replace("-->", "-&gt;");
        writeln!(
            output,
            "{} --> {}\n{text}\n",
            timestamp(start),
            timestamp(end)
        )
        .expect("writing to a String cannot fail");
        Ok(())
    }
}

fn milliseconds(samples: u64) -> u64 {
    samples.saturating_add(SAMPLES_PER_MS / 2) / SAMPLES_PER_MS
}

fn timestamp(ms: u64) -> String {
    let seconds = ms / 1000;
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        seconds / 3600,
        seconds / 60 % 60,
        seconds % 60,
        ms % 1000
    )
}
