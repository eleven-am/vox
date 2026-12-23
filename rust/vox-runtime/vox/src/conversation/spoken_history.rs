use std::{collections::VecDeque, future::pending, time::Duration};

use sherpa_onnx::LinearResampler;
use tokio::{sync::oneshot, task::JoinHandle, time::timeout};
use vox_stt::{Stt, MAX_SPOKEN_PREFIX_SECONDS, SAMPLE_RATE};

use crate::grpc::wire::ConversationResponseSpokenText;

use super::response::Identity;

const RESOLUTION_BUDGET: Duration = Duration::from_millis(350);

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

    pub(crate) fn stop_tracking_tail(&mut self) {
        self.incomplete = true;
        self.spans.clear();
        self.capture = Vec::new();
    }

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

pub(crate) struct Snapshot {
    completed: String,
    tail: Tail,
}

enum Tail {
    None,
    Omitted {
        played_ms: u32,
    },
    Captured {
        text: String,
        samples: Vec<i16>,
        rate: u32,
        played_ms: u32,
    },
}

impl Snapshot {
    #[cfg(test)]
    pub(crate) fn completed_text(&self) -> &str {
        &self.completed
    }

    fn into_resolution(self, id: Identity) -> (ConversationResponseSpokenText, Option<Partial>) {
        let (partial_status, played_audio_ms, partial) = match self.tail {
            Tail::None => ("not_needed", 0, None),
            Tail::Omitted { played_ms } => ("partial_omitted", played_ms, None),
            Tail::Captured {
                text,
                samples,
                rate,
                played_ms,
            } => (
                "partial_omitted",
                played_ms,
                Some(Partial {
                    text,
                    samples,
                    rate,
                }),
            ),
        };
        (
            ConversationResponseSpokenText {
                response_id: id.response,
                generation_id: id.generation,
                spoken_text: self.completed,
                partial_status: partial_status.into(),
                played_audio_ms,
            },
            partial,
        )
    }
}

struct Partial {
    text: String,
    samples: Vec<i16>,
    rate: u32,
}

impl Partial {
    async fn resolve(
        self,
        stt: Stt,
        mut event: ConversationResponseSpokenText,
    ) -> ConversationResponseSpokenText {
        let result = timeout(RESOLUTION_BUDGET, self.transcribe(stt)).await;
        match result {
            Ok(Ok(transcript)) => {
                let prefix = confirmed_prefix(&self.text, &transcript);
                if !prefix.is_empty() {
                    event.spoken_text.push_str(prefix);
                    event.partial_status = "matched".into();
                }
            }
            Ok(Err(vox_stt::Error::Busy)) => (),
            Ok(Err(_)) | Err(_) => event.partial_status = "resolver_failed".into(),
        }
        event
    }

    async fn transcribe(&self, stt: Stt) -> vox_stt::Result<String> {
        let samples: Vec<_> = self
            .samples
            .iter()
            .map(|sample| vox_runtime::pcm::i16_to_f32(*sample))
            .collect();
        let audio = if self.rate == SAMPLE_RATE {
            samples
        } else {
            let mut resampler = LinearResampler::create(self.rate as i32, SAMPLE_RATE as i32)
                .ok_or(vox_stt::Error::Configuration(
                    "could not resample spoken audio",
                ))?;
            resampler.resample(&samples, true)
        };
        stt.transcribe_spoken_prefix(audio).await
    }
}

pub(super) fn unavailable(id: Identity) -> ConversationResponseSpokenText {
    ConversationResponseSpokenText {
        response_id: id.response,
        generation_id: id.generation,
        partial_status: "playout_unavailable".into(),
        ..Default::default()
    }
}

pub(super) enum Resolution {
    Ready(ConversationResponseSpokenText),
    Pending(PendingResolution),
}

fn clean_event(mut event: ConversationResponseSpokenText) -> ConversationResponseSpokenText {
    event.spoken_text = event.spoken_text.trim().to_owned();
    event
}

impl Resolution {
    pub(super) fn start(id: Identity, snapshot: Option<Snapshot>, stt: Stt) -> Self {
        let Some(snapshot) = snapshot else {
            return Self::Ready(unavailable(id));
        };
        let (fallback, partial) = snapshot.into_resolution(id);
        let Some(partial) = partial else {
            return Self::Ready(clean_event(fallback));
        };
        let (result, ready) = oneshot::channel();
        let event = fallback.clone();
        let task = tokio::spawn(async move {
            let _ = result.send(clean_event(partial.resolve(stt, event).await));
        });
        Self::Pending(PendingResolution {
            fallback: clean_event(fallback),
            ready,
            task,
        })
    }
}

pub(super) struct PendingResolution {
    fallback: ConversationResponseSpokenText,
    ready: oneshot::Receiver<ConversationResponseSpokenText>,
    task: JoinHandle<()>,
}

impl PendingResolution {
    pub(super) async fn ready(job: Option<&mut Self>) -> Option<ConversationResponseSpokenText> {
        match job {
            Some(job) => Some(
                (&mut job.ready)
                    .await
                    .unwrap_or_else(|_| job.fallback.clone()),
            ),
            None => pending().await,
        }
    }

    pub(super) fn without_waiting(mut self) -> ConversationResponseSpokenText {
        self.ready
            .try_recv()
            .unwrap_or_else(|_| self.fallback.clone())
    }
}

impl Drop for PendingResolution {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn confirmed_prefix<'a>(source: &'a str, transcript: &str) -> &'a str {
    let mut matching_end = 0;
    let mut confirmed_end = 0;
    for ((end, word), (_, heard_word)) in words(source).zip(words(transcript)) {
        if word != heard_word {
            break;
        }
        confirmed_end = matching_end;
        matching_end = end;
    }
    &source[..confirmed_end]
}

fn words(text: &str) -> impl Iterator<Item = (usize, String)> + '_ {
    let mut offset = 0;
    text.split_inclusive(char::is_whitespace)
        .filter_map(move |part| {
            offset += part.len();
            let token = part.trim_end_matches(|c: char| {
                c.is_whitespace() || c.is_ascii_punctuation() || matches!(c, '”' | '’' | '»' | '。')
            });
            let word: String = token
                .trim_start_matches(|c: char| !c.is_alphanumeric())
                .chars()
                .flat_map(|symbol| match symbol {
                    '’' => '\''.to_lowercase(),
                    _ => symbol.to_lowercase(),
                })
                .collect();
            (!word.is_empty()).then_some((offset - part.len() + token.len(), word))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn matching_does_not_skip_mismatches_or_claim_the_last_unanchored_word() {
        assert_eq!(
            confirmed_prefix("  Où est le café ?", "où est le ca"),
            "  Où est"
        );
        assert_eq!(confirmed_prefix("Turn left next.", "turn lift next"), "");
        assert_eq!(confirmed_prefix("Turn left next.", "turn left"), "Turn");
        assert_eq!(
            confirmed_prefix("Turn left next.", "turn left next"),
            "Turn left"
        );
        assert_eq!(confirmed_prefix("Turn left.", "turn"), "");
        assert_eq!(confirmed_prefix("Turn left.", "right turn left"), "");
        assert_eq!(confirmed_prefix("cafe\u{301} then", "cafe then"), "");
        assert_eq!(
            confirmed_prefix("cafe\u{301} then", "cafe\u{301} then"),
            "cafe\u{301}"
        );
    }

    #[tokio::test]
    async fn finalization_drops_a_slow_resolution_and_returns_only_completed_text() {
        let (tx, ready) = oneshot::channel();
        let fallback = ConversationResponseSpokenText {
            spoken_text: "Fully sent.".into(),
            partial_status: "partial_omitted".into(),
            ..unavailable(identity())
        };
        let job = PendingResolution {
            fallback,
            ready,
            task: tokio::spawn(pending()),
        };
        let event = job.without_waiting();
        assert_eq!(event.spoken_text, "Fully sent.");
        assert_eq!(event.partial_status, "partial_omitted");
        assert!(tx.is_closed());
    }
}
