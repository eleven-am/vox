//! Decoding `session.update`, including Python Vox's legacy field names.

use serde::Deserialize;
use serde_json::{Map, Value};

use super::{invalid, parse};
use crate::{conversation::Error, grpc::wire};

/// The `session.update` payload after legacy aliases are resolved.
#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct Session {
    stt_model: String,
    tts_model: String,
    voice: Option<String>,
    language: Option<String>,
    sample_rate: Option<u32>,
    turn_profile: String,
    turn_detector: String,
    vad_backend: String,
    turn_previews: Option<bool>,
    include_word_timestamps: Option<bool>,
    speech_context: Option<bool>,
    turn_policy: Option<Policy>,
}

impl Session {
    /// Decodes a `session.update` payload, optionally wrapped in `session`;
    /// canonical fields win over their legacy aliases.
    pub(super) fn decode(payload: Value) -> Result<Self, Error> {
        let Value::Object(mut fields) = payload else {
            return Err(invalid("Expected an object payload"));
        };
        if let Some(Value::Object(session)) = fields.remove("session") {
            fields = session;
        }
        for (field, section, legacy) in [
            (
                "stt_model",
                "input_audio_transcription",
                "input_audio_transcription.model",
            ),
            (
                "tts_model",
                "output_audio_generation",
                "output_audio_generation.model",
            ),
        ] {
            let nested = fields.remove(section).and_then(|value| match value {
                Value::Object(mut section) => section.remove("model"),
                _ => None,
            });
            let flat = fields.remove(legacy);
            select_session_value(&mut fields, field, nested.into_iter().chain(flat));
        }
        for (field, legacy) in [
            ("turn_profile", "profile"),
            ("turn_detector", "eou_model"),
            ("vad_backend", "vad"),
        ] {
            let alias = fields.remove(legacy);
            select_session_value(&mut fields, field, alias);
        }
        let policy = fields.remove("turn_policy");
        let legacy = fields.remove("policy");
        if let Some(policy) = [policy, legacy]
            .into_iter()
            .flatten()
            .find(Value::is_object)
        {
            fields.insert("turn_policy".into(), policy);
        }
        parse(Value::Object(fields))
    }
}

fn select_session_value(
    fields: &mut Map<String, Value>,
    field: &str,
    aliases: impl IntoIterator<Item = Value>,
) {
    if fields.get(field).is_some_and(session_value_present) {
        return;
    }
    fields.remove(field);
    if let Some(value) = aliases.into_iter().find(session_value_present) {
        fields.insert(field.into(), value);
    }
}

fn session_value_present(value: &Value) -> bool {
    !value.is_null() && value.as_str() != Some("")
}

impl From<Session> for wire::ConversationSessionUpdate {
    fn from(session: Session) -> Self {
        Self {
            stt_model: session.stt_model,
            tts_model: session.tts_model,
            voice: session.voice.unwrap_or_default(),
            language: session.language.unwrap_or_default(),
            sample_rate: session.sample_rate.unwrap_or_default(),
            turn_profile: session.turn_profile,
            turn_detector: session.turn_detector,
            vad_backend: session.vad_backend,
            turn_previews: session.turn_previews.unwrap_or_default(),
            include_word_timestamps: session.include_word_timestamps.unwrap_or_default(),
            speech_context: session.speech_context.unwrap_or_default(),
            policy: session.turn_policy.map(Into::into),
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct Policy {
    allow_interrupt_while_speaking: Option<bool>,
    partial_interrupts: Option<bool>,
    min_interrupt_duration_ms: Option<u32>,
    max_endpointing_delay_ms: Option<u32>,
    false_interruption_timeout_ms: Option<u32>,
    min_interrupt_words: Option<u32>,
    dynamic_endpointing: Option<bool>,
    min_endpointing_delay_ms: Option<u32>,
    speaking_interrupt_min_duration_ms: Option<u32>,
    speaking_interrupt_min_words: Option<u32>,
    self_echo_min_words: Option<u32>,
    self_echo_min_overlap: Option<f32>,
    aec_warmup_ms: Option<u32>,
    backchannel_end_cooldown_ms: Option<u32>,
    vad_min_silence_ms: Option<u32>,
}

impl From<Policy> for wire::ConversationTurnPolicy {
    fn from(p: Policy) -> Self {
        Self {
            allow_interrupt_while_speaking: p.allow_interrupt_while_speaking,
            partial_interrupts: p.partial_interrupts,
            min_interrupt_duration_ms: p.min_interrupt_duration_ms,
            max_endpointing_delay_ms: p.max_endpointing_delay_ms,
            false_interruption_timeout_ms: p.false_interruption_timeout_ms,
            min_interrupt_words: p.min_interrupt_words,
            dynamic_endpointing: p.dynamic_endpointing,
            min_endpointing_delay_ms: p.min_endpointing_delay_ms,
            speaking_interrupt_min_duration_ms: p.speaking_interrupt_min_duration_ms,
            speaking_interrupt_min_words: p.speaking_interrupt_min_words,
            self_echo_min_words: p.self_echo_min_words,
            self_echo_min_overlap: p.self_echo_min_overlap,
            aec_warmup_ms: p.aec_warmup_ms,
            backchannel_end_cooldown_ms: p.backchannel_end_cooldown_ms,
            vad_min_silence_ms: p.vad_min_silence_ms,
        }
    }
}
