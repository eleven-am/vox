//! Playing one fixture into a call and recording the transcripts and previews it produces.

use crate::conversation_stream::next_reply;
use crate::live_grpc::audio_clock::{audio_time, ms, TAIL};
use crate::live_grpc::call::{disconnect, open_with_previews, play, Client, Replies};
use crate::transcript_text::words;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use tokio::time::Instant;
use vox::grpc::wire;
use vox::grpc::wire::converse_server_message::Msg as Reply;
use vox::Vox;
use vox_stt::SAMPLE_RATE;

pub(crate) struct ReceivedFinal {
    pub(crate) at: Instant,
    pub(crate) end_sample: usize,
    pub(crate) text: String,
    pub(crate) eou_probability: Option<f32>,
    pub(crate) preview_id: Option<u64>,
}

impl ReceivedFinal {
    pub(crate) fn replay_measurement(&self, fixture_end: Instant) -> serde_json::Value {
        let received_from_fixture_end_ms = if self.at >= fixture_end {
            ms(self.at.duration_since(fixture_end))
        } else {
            -ms(fixture_end.duration_since(self.at))
        };
        json!({
            "text": self.text,
            "speech_end_ms": ms(audio_time(self.end_sample)),
            "received_from_fixture_end_ms": received_from_fixture_end_ms,
            "eou_probability": self.eou_probability,
        })
    }
}

pub(crate) struct TurnObservation {
    pub(crate) last_word: Instant,
    pub(crate) events: TurnEvents,
}

impl TurnObservation {
    pub(crate) fn report(&self) -> Vec<serde_json::Value> {
        self.events
            .finals
            .iter()
            .map(|value| value.replay_measurement(self.last_word))
            .collect()
    }
}

#[derive(Default)]
pub(crate) struct TurnEvents {
    pub(crate) finals: Vec<ReceivedFinal>,
    pub(crate) previews: BTreeMap<u64, String>,
    pub(crate) previews_revoked_before_final: BTreeSet<u64>,
}

impl TurnEvents {
    pub(crate) fn preview_was_revoked(&self, transcript: &str) -> bool {
        let expected = words(transcript);
        self.previews_revoked_before_final
            .iter()
            .filter_map(|id| self.previews.get(id))
            .any(|text| words(text) == expected)
    }

    pub(crate) fn final_uses_preview(&self) -> bool {
        let [final_text] = self.finals.as_slice() else {
            return false;
        };
        final_text.preview_id.is_some_and(|id| {
            !self.previews_revoked_before_final.contains(&id)
                && self.previews.get(&id) == Some(&final_text.text)
        })
    }
}

pub(crate) async fn observe_turn(client: &mut Client, vox: &Vox, pcm: &[i16]) -> TurnObservation {
    let (commands, mut replies) = open_with_previews(client).await;
    let start = Instant::now();
    let ((), events) = tokio::join!(
        play(&commands, start, pcm, TAIL),
        read_turn_events(&mut replies, start + audio_time(pcm.len() + TAIL)),
    );
    disconnect(commands, replies, vox).await;
    TurnObservation {
        last_word: start + audio_time(pcm.len()),
        events,
    }
}

pub(crate) async fn read_turn_events(replies: &mut Replies, deadline: Instant) -> TurnEvents {
    let mut events = TurnEvents::default();
    while let Ok(event) = tokio::time::timeout_at(deadline, next_reply(replies)).await {
        match event {
            Reply::TranscriptDone(event) => events.finals.push(received_final(event)),
            Reply::TurnPreview(event) if events.finals.is_empty() => {
                events.previews.insert(event.preview_id, event.transcript);
            }
            Reply::TurnPreviewRevoked(event) if events.finals.is_empty() => {
                if events.previews.contains_key(&event.preview_id) {
                    events
                        .previews_revoked_before_final
                        .insert(event.preview_id);
                }
            }
            _ => (),
        }
    }
    events
}

pub(crate) fn received_final(event: wire::ConversationTranscriptDone) -> ReceivedFinal {
    assert!(
        event.language.is_empty(),
        "recognizer did not supply a language"
    );
    ReceivedFinal {
        at: Instant::now(),
        end_sample: event.end_ms as usize * SAMPLE_RATE as usize / 1000,
        text: event.transcript,
        eou_probability: event.eou_probability,
        preview_id: event.preview_id,
    }
}
