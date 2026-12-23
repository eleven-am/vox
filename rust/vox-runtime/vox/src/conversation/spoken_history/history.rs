//! What of a reply has been sent: whole text spans and the audio of the
//! span still playing.

use std::collections::VecDeque;

use vox_stt::MAX_SPOKEN_PREFIX_SECONDS;

use super::snapshot::{Snapshot, Tail};

/// The playout history of one reply, fed by the transport as audio is sent.
pub(crate) struct History {
    sample_rate: u32,
    sent_samples: u64,
    span_start: u64,
    spans: VecDeque<Span>,
    completed: String,
    capture: Vec<i16>,
    capture_exceeded: bool,
    incomplete: bool,
}

struct Span {
    text: String,
    end: Option<u64>,
}

impl History {
    /// An empty history for audio at `sample_rate`.
    pub(crate) fn new(sample_rate: u32) -> Self {
        Self {
            sample_rate,
            sent_samples: 0,
            span_start: 0,
            spans: VecDeque::new(),
            completed: String::new(),
            capture: Vec::new(),
            capture_exceeded: false,
            incomplete: false,
        }
    }

    /// Starts a text span whose audio follows; an unsized previous span
    /// makes the tail untrackable.
    pub(crate) fn start_span(&mut self, text: String) {
        if self.incomplete {
            return;
        }
        if self.spans.back().is_some_and(|span| span.end.is_none()) {
            self.stop_tracking_tail();
            return;
        }
        self.spans.push_back(Span { text, end: None });
    }

    /// Ends the current span at sent-audio sample `end`.
    pub(crate) fn size_span(&mut self, end: u64) {
        if let Some(span) = self.spans.back_mut() {
            if span.end.is_some() {
                self.stop_tracking_tail();
                return;
            }
            span.end = Some(end);
            self.complete_spans();
        }
    }

    /// Records audio actually sent to the user, completing spans it finishes.
    pub(crate) fn observe_sent(&mut self, mut samples: &[i16]) {
        while !samples.is_empty() && !self.incomplete {
            let Some(span) = self.spans.front() else {
                self.stop_tracking_tail();
                break;
            };
            let count = span.end.map_or(samples.len(), |end| {
                samples
                    .len()
                    .min(end.saturating_sub(self.sent_samples) as usize)
            });
            let (played, remaining) = samples.split_at(count);
            self.sent_samples += count as u64;
            self.capture(played);
            self.complete_spans();
            samples = remaining;
        }
    }

    fn capture(&mut self, samples: &[i16]) {
        if self.capture_exceeded {
            return;
        }
        let limit = (self.sample_rate * MAX_SPOKEN_PREFIX_SECONDS) as usize;
        if self.capture.len() + samples.len() > limit {
            self.capture = Vec::new();
            self.capture_exceeded = true;
        } else {
            self.capture.extend_from_slice(samples);
        }
    }

    fn complete_spans(&mut self) {
        while let Some(end) = self.spans.front().and_then(|span| span.end) {
            if end > self.sent_samples {
                break;
            }
            if end <= self.span_start || end != self.sent_samples {
                self.stop_tracking_tail();
                break;
            }
            let span = self.spans.pop_front().unwrap();
            self.completed.push_str(&span.text);
            self.span_start = end;
            self.capture = Vec::new();
            self.capture_exceeded = false;
        }
    }

    /// Gives up on matching the unfinished tail; completed spans stand.
    pub(crate) fn stop_tracking_tail(&mut self) {
        self.incomplete = true;
        self.spans.clear();
        self.capture = Vec::new();
    }

    /// Freezes the history when its reply ends.
    pub(crate) fn snapshot(self) -> Snapshot {
        let played = self.sent_samples - self.span_start;
        let played_ms = (played * 1000 / u64::from(self.sample_rate)) as u32;
        let partial = self.spans.into_iter().next();
        let tail = match partial {
            Some(span) if played > 0 && !self.capture_exceeded && !self.incomplete => {
                Tail::Captured {
                    text: span.text,
                    samples: self.capture,
                    rate: self.sample_rate,
                    played_ms,
                }
            }
            _ if self.incomplete || played > 0 => Tail::Omitted { played_ms },
            _ => Tail::None,
        };
        Snapshot {
            completed: self.completed,
            tail,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conversation::response::Identity;

    fn identity() -> Identity {
        Identity {
            response: "r1".into(),
            generation: "g1".into(),
        }
    }

    #[test]
    fn frame_crossing_a_span_boundary_retains_only_the_current_prefix_audio() {
        let mut history = History::new(1_000);
        history.start_span("One. ".into());
        history.size_span(3);
        history.start_span("Two three.".into());
        history.size_span(8);
        history.observe_sent(&[101, 102, 103, 201, 202]);
        let (event, partial) = history.snapshot().into_resolution(identity());
        assert_eq!(event.spoken_text, "One. ");
        assert_eq!(event.played_audio_ms, 2);
        assert_eq!(partial.unwrap().samples, [201, 202]);
    }

    #[test]
    fn published_text_without_sent_audio_is_not_history() {
        let mut history = History::new(1_000);
        history.start_span("Never sent.".into());
        history.size_span(12);
        let (event, partial) = history.snapshot().into_resolution(identity());
        assert_eq!(event.partial_status, "not_needed");
        assert!(event.spoken_text.is_empty());
        assert!(partial.is_none());
    }

    #[test]
    fn an_over_limit_span_holds_no_pcm_and_can_still_complete() {
        let mut history = History::new(10);
        history.start_span("First sentence. ".into());
        history.observe_sent(&[12; 31]);
        assert!(history.capture.is_empty());
        history.size_span(31);
        history.start_span("Second sentence.".into());
        history.observe_sent(&[13; 31]);
        let (event, partial) = history.snapshot().into_resolution(identity());
        assert_eq!(event.spoken_text, "First sentence. ");
        assert_eq!(event.partial_status, "partial_omitted");
        assert!(partial.is_none());
    }
}
