//! What the user actually heard of a reply that ended early: the text of the
//! spans that finished playing, and the part of the playing span that a
//! quick re-transcription of its played audio confirms.

mod history;
mod snapshot;

use std::{future::pending, time::Duration};

use sherpa_onnx::LinearResampler;
use tokio::{sync::oneshot, task::JoinHandle, time::timeout};
use vox_stt::{Stt, SAMPLE_RATE};

pub(crate) use self::{history::History, snapshot::Snapshot};
use super::response::Identity;
use crate::grpc::wire::ConversationResponseSpokenText;

const RESOLUTION_BUDGET: Duration = Duration::from_millis(350);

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
            let resampler = LinearResampler::create(self.rate as i32, SAMPLE_RATE as i32).ok_or(
                vox_stt::Error::Configuration("could not resample spoken audio"),
            )?;
            resampler.resample(&samples, true)
        };
        stt.transcribe_spoken_prefix(audio).await
    }
}

/// The spoken-text event for a reply whose transport does not report playout.
pub(super) fn unavailable(id: Identity) -> ConversationResponseSpokenText {
    ConversationResponseSpokenText {
        response_id: id.response,
        generation_id: id.generation,
        partial_status: "playout_unavailable".into(),
        ..Default::default()
    }
}

/// A reply's spoken text: ready now, or waiting on the tail's transcription.
pub(super) enum Resolution {
    Ready(ConversationResponseSpokenText),
    Pending(PendingResolution),
}

fn clean_event(mut event: ConversationResponseSpokenText) -> ConversationResponseSpokenText {
    event.spoken_text = event.spoken_text.trim().to_owned();
    event
}

impl Resolution {
    /// Resolves reply `id` from its playout `snapshot`, transcribing the
    /// played tail on a background task when there is one.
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

/// A spoken-text resolution waiting for its tail transcription, with the
/// completed-span text to publish if it is not waited for.
pub(super) struct PendingResolution {
    fallback: ConversationResponseSpokenText,
    ready: oneshot::Receiver<ConversationResponseSpokenText>,
    task: JoinHandle<()>,
}

impl PendingResolution {
    /// The resolved event once transcription finishes; never resolves
    /// without a pending job.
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

    /// The resolved event if transcription already finished, otherwise the
    /// completed-span text alone.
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
