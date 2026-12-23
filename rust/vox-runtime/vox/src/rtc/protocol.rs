use base64::{engine::general_purpose::STANDARD, Engine};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use webrtc::peer_connection::RTCIceCandidateInit;

use super::{ControlCommand, ControlEvent};
use crate::conversation::Error;
use crate::grpc::wire::{
    self, converse_client_message::Msg as Command, converse_server_message::Msg as Event,
};

pub(super) fn browser_command(
    name: &str,
    payload: Value,
    media: bool,
) -> Result<ControlCommand, Error> {
    if !payload.is_object() {
        return Err(invalid("Expected an object payload"));
    }
    match name {
        "rtc.offer" if media => {
            let body: BrowserOffer = parse(payload)?;
            let offer = body.offer.unwrap_or(Description {
                kind: body.kind,
                sdp: body.sdp,
            });
            Ok(ControlCommand::Offer(wire::RtcControlOffer {
                offer: Some(wire::RtcSessionDescription {
                    r#type: if offer.kind.is_empty() {
                        "offer".into()
                    } else {
                        offer.kind
                    },
                    sdp: offer.sdp,
                }),
                restart: body.restart,
                generation: body.generation,
            }))
        }
        "rtc.ice_candidate" if media => {
            let body: Candidate = parse(payload)?;
            let candidate = match body.candidate {
                None => None,
                Some(CandidateBody::String(candidate)) if candidate.is_empty() => None,
                Some(CandidateBody::String(candidate)) => Some(RTCIceCandidateInit {
                    candidate,
                    sdp_mid: body.sdp_mid,
                    sdp_mline_index: body.sdp_m_line_index,
                    ..Default::default()
                }),
                Some(CandidateBody::Object(candidate)) if candidate.candidate.is_empty() => None,
                Some(CandidateBody::Object(candidate)) => Some(candidate),
            };
            Ok(ControlCommand::Candidate {
                candidate,
                generation: body.generation,
            })
        }
        "rtc.close" if media => {
            let body: Close = parse(payload)?;
            Ok(ControlCommand::Close(body.reason))
        }
        "client.event" if media => {
            let body: ApplicationEvent = parse(payload)?;
            Ok(ControlCommand::ToBrowser(body))
        }
        _ => conversation_command(name, payload, media).map(ControlCommand::Conversation),
    }
}

fn conversation_command(name: &str, payload: Value, media: bool) -> Result<Command, Error> {
    match name {
        "session.update" => Ok(Command::SessionUpdate(Session::decode(payload)?.into())),
        "input_audio_buffer.append" if !media => {
            let body: Audio = parse(payload)?;
            let pcm16 = STANDARD
                .decode(body.audio)
                .map_err(|_| invalid("Invalid base64 audio"))?;
            Ok(Command::AudioAppend(wire::ConversationAudioAppend {
                pcm16,
                sample_rate: body.sample_rate,
            }))
        }
        "response.start" => {
            let body = Reply::new(&payload);
            Ok(Command::ResponseStart(wire::ConversationResponseStart {
                generation_id: body.generation_id()?,
                supersedes_generation_id: body.supersedes_generation_id()?,
                allow_interruptions: body.allow_interruptions()?,
                output: body.output()?,
            }))
        }
        "response.delta" => {
            let body = Reply::new(&payload);
            Ok(Command::ResponseDelta(wire::ConversationResponseDelta {
                generation_id: body.generation_id()?,
                delta: body.text(["delta", "text"])?,
                allow_interruptions: body.allow_interruptions()?,
            }))
        }
        "response.commit" => Ok(Command::ResponseCommit(wire::ConversationResponseCommit {
            generation_id: Reply::new(&payload).generation_id()?,
        })),
        "response.cancel" => Ok(Command::ResponseCancel(wire::ConversationResponseCancel {
            generation_id: Reply::new(&payload).generation_id()?,
        })),
        "response.replace_text" => {
            let body = Reply::new(&payload);
            Ok(Command::ResponseReplaceText(
                wire::ConversationResponseReplaceText {
                    text: body.text(["text", "delta"])?,
                    allow_interruptions: body.allow_interruptions()?,
                },
            ))
        }
        _ => Err(invalid("Unknown conversation command")),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct BrowserOffer {
    offer: Option<Description>,
    #[serde(rename = "type", alias = "sdpType", alias = "sdp_type")]
    kind: String,
    sdp: String,
    restart: bool,
    generation: Option<u64>,
}
#[derive(Deserialize, Default)]
#[serde(default)]
struct Description {
    #[serde(rename = "type", alias = "sdpType", alias = "sdp_type")]
    kind: String,
    sdp: String,
}

#[derive(Deserialize)]
struct Candidate {
    candidate: Option<CandidateBody>,
    generation: Option<u64>,
    #[serde(rename = "sdpMid", alias = "sdp_mid")]
    sdp_mid: Option<String>,
    #[serde(rename = "sdpMLineIndex", alias = "sdp_m_line_index")]
    sdp_m_line_index: Option<u16>,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum CandidateBody {
    String(String),
    Object(RTCIceCandidateInit),
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Close {
    reason: String,
}

#[derive(Clone, Deserialize, serde::Serialize)]
pub(super) struct ApplicationEvent {
    pub(super) event: String,
    #[serde(default)]
    pub(super) payload: Value,
}

impl ApplicationEvent {
    pub(super) fn valid(&self) -> bool {
        !self.event.trim().is_empty()
            && self.event.len() <= 128
            && !self.event.chars().any(char::is_control)
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Session {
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
    fn decode(payload: Value) -> Result<Self, Error> {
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

#[derive(Deserialize)]
struct Audio {
    audio: String,
    #[serde(default)]
    sample_rate: u32,
}
struct Reply<'a> {
    nested: Option<&'a Value>,
    root: &'a Value,
}

impl<'a> Reply<'a> {
    fn new(root: &'a Value) -> Self {
        Self {
            nested: root.get("response").filter(|value| value.is_object()),
            root,
        }
    }

    fn envelopes(&self) -> impl Iterator<Item = &'a Value> {
        self.nested.into_iter().chain([self.root])
    }

    fn generation_id(&self) -> Result<String, Error> {
        let value = self.envelopes().find_map(|payload| {
            reply_id(payload, "generation_id", "generationId").filter(|value| !value.is_null())
        });
        Ok(reply_string(value)?.trim().to_owned())
    }

    fn supersedes_generation_id(&self) -> Result<String, Error> {
        let value = [Some(self.root), self.nested]
            .into_iter()
            .flatten()
            .find_map(|payload| {
                reply_id(
                    payload,
                    "supersedes_generation_id",
                    "supersedesGenerationId",
                )
            });
        reply_string(value)
    }

    fn text(&self, keys: [&str; 2]) -> Result<String, Error> {
        let value = self.envelopes().find_map(|payload| {
            keys.into_iter()
                .find_map(|key| payload.get(key).filter(|value| !value.is_null()))
        });
        reply_string(value)
    }

    fn allow_interruptions(&self) -> Result<Option<bool>, Error> {
        match self
            .envelopes()
            .find_map(|payload| payload.get("allow_interruptions"))
        {
            None => Ok(None),
            Some(Value::Null) => Ok(Some(false)),
            Some(value) => value
                .as_bool()
                .map(Some)
                .ok_or_else(|| invalid("Expected a boolean allow_interruptions")),
        }
    }

    fn output(&self) -> Result<Option<wire::ConversationResponseOutput>, Error> {
        self.envelopes()
            .find_map(|payload| payload.get("output"))
            .filter(|value| !value.is_null())
            .map(|value| parse::<Output>(value.clone())?.wire())
            .transpose()
    }
}

fn reply_id<'a>(payload: &'a Value, canonical: &str, alias: &str) -> Option<&'a Value> {
    payload.get(canonical).or_else(|| payload.get(alias))
}

fn reply_string(value: Option<&Value>) -> Result<String, Error> {
    match value {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(value)) => Ok(value.clone()),
        Some(_) => Err(invalid(
            "Expected reply text and generation IDs to be strings",
        )),
    }
}
#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct Output {
    model: Option<String>,
    voice: Option<String>,
    language: Option<String>,
    speed: Option<f32>,
    params: Option<serde_json::Map<String, Value>>,
}

impl Output {
    fn wire(self) -> Result<wire::ConversationResponseOutput, Error> {
        let params = self
            .params
            .map(|params| {
                crate::grpc::json_struct(params)
                    .ok_or_else(|| invalid("Invalid conversation payload"))
            })
            .transpose()?;
        Ok(wire::ConversationResponseOutput {
            model: self.model,
            voice: self.voice,
            language: self.language,
            speed: self.speed,
            params,
        })
    }
}

fn parse<T: serde::de::DeserializeOwned>(payload: Value) -> Result<T, Error> {
    serde_json::from_value(payload).map_err(|_| invalid("Invalid conversation payload"))
}

fn invalid(message: &'static str) -> Error {
    Error::Invalid(message.into())
}

pub(super) fn outgoing(event: ControlEvent, id: &str) -> (&'static str, Value) {
    let (name, mut payload) = match event {
        ControlEvent::Attached => ("rtc.session.attached", json!({"provider":"pondsocket"})),
        ControlEvent::Answer { answer, generation } => (
            "rtc.answer",
            json!({"answer":{"type":answer.r#type,"sdp":answer.sdp},"generation":generation}),
        ),
        ControlEvent::Candidate {
            candidate,
            generation,
        } => (
            "rtc.ice_candidate",
            json!({"candidate":candidate,"generation":generation}),
        ),
        ControlEvent::PeerState {
            event,
            state,
            generation,
        } => (event, json!({"state":state,"generation":generation})),
        ControlEvent::Error {
            code,
            message,
            recoverable,
            generation,
        } => (
            "rtc.signaling_error",
            json!({"code":code,"message":message,"recoverable":recoverable,"generation":generation}),
        ),
        ControlEvent::Disconnected(reason) => ("rtc.client.disconnected", json!({"reason":reason})),
        ControlEvent::Closed(reason) => ("rtc.session.closed", json!({"reason":reason})),
        ControlEvent::FromBrowser(event) => (
            "browser.event",
            json!({"event":event.event,"payload":event.payload}),
        ),
        ControlEvent::Conversation(event) => conversation_event(event),
        ControlEvent::SessionConfigured {
            session,
            speech_context,
            word_timestamps,
        } => (
            "session.created",
            session_created(session, speech_context, word_timestamps),
        ),
    };
    scope_payload(&mut payload, id);
    (name, payload)
}

fn scope_payload(payload: &mut Value, id: &str) {
    if let Some(fields) = payload.as_object_mut() {
        fields.insert("session_id".into(), json!(id));
        fields.retain(|key, value| !value.is_null() || key == "candidate" || key == "payload");
    }
}

pub(super) fn native_event(event: &Event, id: &str) -> Option<ApplicationEvent> {
    if !matches!(
        event,
        Event::SpeechStarted(_)
            | Event::SpeechStopped(_)
            | Event::TranscriptDelta(_)
            | Event::TranscriptDone(_)
            | Event::StateChanged(_)
            | Event::InterruptionDetected(_)
            | Event::InterruptionFalsePositive(_)
            | Event::ResponseCreated(_)
            | Event::ResponseDone(_)
            | Event::ResponseCancelled(_)
            | Event::ResponseSpokenText(_)
            | Event::AudioSuspend(_)
            | Event::AudioResume(_)
            | Event::AudioClear(_)
    ) {
        return None;
    }
    let (event, payload) = outgoing(ControlEvent::Conversation(event.clone()), id);
    Some(ApplicationEvent {
        event: event.into(),
        payload,
    })
}

fn conversation_event(event: Event) -> (&'static str, Value) {
    match event {
        Event::SessionCreated(session) => {
            ("session.created", session_created(session, false, false))
        }
        Event::SpeechStarted(e) => (
            "input_audio_buffer.speech_started",
            json!({"timestamp_ms":e.timestamp_ms}),
        ),
        Event::SpeechStopped(e) => (
            "input_audio_buffer.speech_stopped",
            json!({"timestamp_ms":e.timestamp_ms}),
        ),
        Event::TranscriptDelta(e) => (
            "conversation.item.input_audio_transcription.delta",
            json!({"delta":e.delta,"start_ms":e.start_ms,"end_ms":e.end_ms}),
        ),
        Event::TranscriptDone(e) => {
            let mut payload = json!({"transcript":e.transcript,"language":e.language,"start_ms":e.start_ms,"end_ms":e.end_ms,"eou_probability":e.eou_probability,"preview_id":e.preview_id});
            if let Some(context) = e.speech_context {
                payload["speech_context"] = crate::grpc::struct_json(context);
            }
            if !e.words.is_empty() {
                payload["words"] = Value::Array(e.words.into_iter().map(word_timestamp).collect());
            }
            if !e.entities.is_empty() {
                payload["entities"] = json!(e
                    .entities
                    .into_iter()
                    .map(crate::annotation::Entity::from)
                    .collect::<Vec<_>>());
            }
            if !e.topics.is_empty() {
                payload["topics"] = json!(e.topics);
            }
            (
                "conversation.item.input_audio_transcription.completed",
                payload,
            )
        }
        Event::TurnPreview(e) => (
            "turn.preview",
            json!({"preview_id":e.preview_id,"transcript":e.transcript,"start_ms":e.start_ms,"end_ms":e.end_ms}),
        ),
        Event::TurnPreviewRevoked(e) => {
            ("turn.preview.revoked", json!({"preview_id":e.preview_id}))
        }
        Event::StateChanged(e) => (
            "turn.state_changed",
            json!({"state":e.state,"previous_state":e.previous_state}),
        ),
        Event::TurnEouPredicted(e) => (
            "turn.eou.predicted",
            json!({"probability":e.probability,"threshold":e.threshold,"decision":e.decision,"action":e.action,"delay_ms":e.delay_ms,"turn_detector":e.turn_detector,"start_ms":e.start_ms,"end_ms":e.end_ms}),
        ),
        Event::ResponseCreated(e) => (
            "response.created",
            json!({"response_id":e.response_id,"generation_id":nonempty(e.generation_id),"supersedes_generation_id":nonempty(e.supersedes_generation_id),"output":e.output.map(response_output)}),
        ),
        Event::ResponseCommitted(e) => (
            "response.committed",
            json!({"response_id":e.response_id,"generation_id":nonempty(e.generation_id)}),
        ),
        Event::ResponseDone(e) => (
            "response.done",
            json!({"response_id":e.response_id,"generation_id":nonempty(e.generation_id)}),
        ),
        Event::ResponseCancelled(e) => (
            "response.cancelled",
            json!({"response_id":e.response_id,"generation_id":nonempty(e.generation_id),"reason":e.reason,"superseded_by_generation_id":nonempty(e.superseded_by_generation_id)}),
        ),
        Event::ResponseSpokenText(e) => (
            "response.spoken_text.resolved",
            json!({"response_id":e.response_id,"generation_id":nonempty(e.generation_id),"spoken_text":e.spoken_text,"partial_status":e.partial_status,"played_audio_ms":e.played_audio_ms}),
        ),
        Event::AudioDelta(e) => (
            "response.audio.delta",
            json!({"response_id":e.response_id,"sequence":e.sequence,"sample_rate":e.sample_rate,"audio_format":"pcm16","audio":STANDARD.encode(e.audio)}),
        ),
        Event::AudioClear(e) => (
            "response.audio.clear",
            json!({"response_id":e.response_id,"generation_id":nonempty(e.generation_id),"reason":nonempty(e.reason),"superseded_by_generation_id":nonempty(e.superseded_by_generation_id)}),
        ),
        Event::AudioSuspend(e) => (
            "response.audio.suspend",
            json!({"response_id":e.response_id,"generation_id":nonempty(e.generation_id),"candidate_id":e.candidate_id}),
        ),
        Event::AudioResume(e) => (
            "response.audio.resume",
            json!({"response_id":e.response_id,"generation_id":nonempty(e.generation_id),"candidate_id":e.candidate_id}),
        ),
        Event::InterruptionDetected(e) => (
            "interruption.detected",
            json!({"response_id":e.response_id,"generation_id":nonempty(e.generation_id),"vad_active_ms":e.vad_active_ms,"partial_transcript":e.partial_transcript}),
        ),
        Event::InterruptionFalsePositive(e) => (
            "interruption.false_positive",
            json!({"response_id":e.response_id,"generation_id":nonempty(e.generation_id),"vad_active_ms":e.vad_active_ms,"partial_transcript":e.partial_transcript,"reason":nonempty(e.reason)}),
        ),
        Event::Error(e) => (
            "error",
            json!({"code":e.code,"message":e.message,"recoverable":e.recoverable,"generation_id":nonempty(e.generation_id)}),
        ),
    }
}

fn response_output(output: wire::ConversationResponseOutput) -> Value {
    let mut payload = json!({
        "model": output.model,
        "language": output.language,
        "speed": output.speed,
        "params": crate::grpc::struct_json(output.params.unwrap_or_default()),
    });
    if let Some(voice) = output.voice {
        payload["voice"] = json!(voice);
    }
    payload
}

fn word_timestamp(word: wire::WordTimestamp) -> Value {
    let mut payload = json!({"word": word.word, "start_ms": word.start_ms, "end_ms": word.end_ms});
    if let Some(confidence) = word.confidence {
        payload["confidence"] = json!(confidence);
    }
    payload
}

fn session_created(
    session: wire::ConversationSessionCreated,
    speech_context: bool,
    word_timestamps: bool,
) -> Value {
    let policy = session.policy.map(|policy| {
        json!({
            "allow_interrupt_while_speaking": policy.allow_interrupt_while_speaking,
            "partial_interrupts": policy.partial_interrupts,
        })
    });
    json!({
        "session": {
            "stt_model": session.stt_model,
            "tts_model": session.tts_model,
            "voice": session.voice,
            "language": session.language,
            "sample_rate": session.sample_rate,
            "output_sample_rate": session.sample_rate,
            "output_audio_format": "pcm16",
            "vad_backend": session.vad_backend,
            "turn_profile": session.turn_profile,
            "turn_detector": session.turn_detector,
            "turn_previews": session.turn_previews,
            "turn_policy": policy,
            "include_word_timestamps": word_timestamps,
            "speech_context": speech_context
        }
    })
}

fn nonempty(value: String) -> Option<String> {
    (!value.is_empty()).then_some(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_turn_annotations_reach_control_and_native_browser_events() {
        let event = Event::TranscriptDone(wire::ConversationTranscriptDone {
            transcript: "é Paris".into(),
            language: "fr".into(),
            entities: vec![wire::Entity {
                r#type: "LOCATION".into(),
                text: "Paris".into(),
                start_char: 2,
                end_char: 7,
            }],
            topics: vec!["paris".into()],
            ..Default::default()
        });
        let native = native_event(&event, "rtc_test").unwrap();
        let (name, control) = outgoing(ControlEvent::Conversation(event), "rtc_test");
        assert_eq!(native.event, name);
        assert_eq!(native.payload, control);
        assert_eq!(
            control["entities"],
            json!([{"type":"LOCATION", "text":"Paris", "start_char":2, "end_char":7}])
        );
        assert_eq!(control["topics"], json!(["paris"]));
    }

    #[test]
    fn response_created_preserves_effective_output_and_optional_voice() {
        let event = Event::ResponseCreated(wire::ConversationResponseCreated {
            response_id: "reply".into(),
            generation_id: "generation".into(),
            output: Some(wire::ConversationResponseOutput {
                model: Some("kokoro-tts:v1.0".into()),
                language: Some("en".into()),
                speed: Some(1.0),
                params: Some(prost_types::Struct::default()),
                ..Default::default()
            }),
            ..Default::default()
        });
        let native = native_event(&event, "rtc_test").unwrap();
        let (name, payload) = outgoing(ControlEvent::Conversation(event), "rtc_test");
        assert_eq!(native.event, name);
        assert_eq!(native.payload, payload);
        assert_eq!(
            payload,
            json!({
                "session_id":"rtc_test", "response_id":"reply", "generation_id":"generation",
                "output":{"model":"kokoro-tts:v1.0", "language":"en", "speed":1.0, "params":{}}
            })
        );
    }

    #[test]
    fn nested_reply_text_wins_over_the_root_command_spelling() {
        let payload = json!({
            "generation_id":"root", "delta":"root delta", "text":"root text",
            "allow_interruptions":true,
            "response":{"generation_id":" nested ","generationId":"ignored",
                "text":"nested text","delta":null,"allow_interruptions":null}
        });
        let result = browser_command("response.delta", payload.clone(), true).unwrap();
        let ControlCommand::Conversation(Command::ResponseDelta(delta)) = result else {
            panic!("expected a response delta");
        };
        assert_eq!(delta.generation_id, "nested");
        assert_eq!(delta.delta, "nested text");
        assert_eq!(delta.allow_interruptions, Some(false));

        let result = browser_command(
            "response.replace_text",
            json!({"text":"root text","response":{"delta":"nested delta"}}),
            true,
        )
        .unwrap();
        let ControlCommand::Conversation(Command::ResponseReplaceText(replace)) = result else {
            panic!("expected replacement text");
        };
        assert_eq!(replace.text, "nested delta");
    }

    #[test]
    fn reply_identity_uses_canonical_spelling_per_envelope_and_falls_back_on_null() {
        let result = browser_command(
            "response.commit",
            json!({
                "generation_id":" outer ", "generationId":"ignored",
                "response":{"generation_id":null,"generationId":"ignored nested alias"}
            }),
            true,
        )
        .unwrap();
        let ControlCommand::Conversation(Command::ResponseCommit(commit)) = result else {
            panic!("expected a response commit");
        };
        assert_eq!(commit.generation_id, "outer");

        let result = browser_command(
            "response.cancel",
            json!({
                "generation_id":"outer", "response":{"generationId":"   "}, "output":42
            }),
            true,
        )
        .unwrap();
        let ControlCommand::Conversation(Command::ResponseCancel(cancel)) = result else {
            panic!("expected a response cancellation");
        };
        assert!(cancel.generation_id.is_empty());
    }

    #[test]
    fn response_start_prefers_root_supersession_and_explicit_nested_null_output() {
        let result = browser_command("response.start", json!({
            "generation_id":"root", "supersedes_generation_id":"original", "supersedesGenerationId":"ignored",
            "output":{"voice":"ignored"},
            "response":{"generationId":"new","supersedes_generation_id":"ignored nested","output":null}
        }), true).unwrap();
        let ControlCommand::Conversation(Command::ResponseStart(start)) = result else {
            panic!("expected a response start");
        };
        assert_eq!(start.generation_id, "new");
        assert_eq!(start.supersedes_generation_id, "original");
        assert!(start.output.is_none());
    }

    #[test]
    fn canonical_session_settings_win_when_legacy_aliases_are_also_present() {
        let command = browser_command(
            "session.update",
            json!({
                "stt_model":"ignored-root-model",
                "session":{
                    "stt_model":"parakeet", "input_audio_transcription":{"model":"ignored"},
                    "input_audio_transcription.model":"ignored",
                    "tts_model":"kokoro", "output_audio_generation":{"model":"ignored"},
                    "output_audio_generation.model":"ignored",
                    "turn_profile":"browser_default", "profile":"ignored",
                    "vad_backend":"silero", "vad":"ignored",
                    "turn_detector":"smart-turn", "eou_model":"ignored",
                    "turn_policy":{"allow_interrupt_while_speaking":false},
                    "policy":{"vad_min_silence_ms":800}
                }
            }),
            true,
        )
        .unwrap();
        let ControlCommand::Conversation(Command::SessionUpdate(update)) = command else {
            panic!("expected a session update");
        };
        assert_eq!(update.stt_model, "parakeet");
        assert_eq!(update.tts_model, "kokoro");
        assert_eq!(update.turn_profile, "browser_default");
        assert_eq!(update.vad_backend, "silero");
        assert_eq!(update.turn_detector, "smart-turn");
        let policy = update.policy.unwrap();
        assert_eq!(policy.allow_interrupt_while_speaking, Some(false));
        assert_eq!(policy.vad_min_silence_ms, None);
    }

    #[test]
    fn missing_canonical_settings_use_legacy_fields_in_the_root_payload() {
        let command = browser_command(
            "session.update",
            json!({
                "session":null, "stt_model":"", "tts_model":null,
                "input_audio_transcription":{"model":"parakeet"},
                "input_audio_transcription.model":"ignored",
                "output_audio_generation.model":"kokoro",
                "turn_profile":"", "profile":"browser",
                "vad_backend":null, "vad":"silero",
                "turn_detector":"", "eou_model":"livekit",
                "turn_policy":null, "policy":{"partial_interrupts":false},
                "voice":null, "language":null, "sample_rate":null,
                "speech_context":null, "include_word_timestamps":null
            }),
            true,
        )
        .unwrap();
        let ControlCommand::Conversation(Command::SessionUpdate(update)) = command else {
            panic!("expected a session update");
        };
        assert_eq!(update.stt_model, "parakeet");
        assert_eq!(update.tts_model, "kokoro");
        assert_eq!(update.turn_profile, "browser");
        assert_eq!(update.vad_backend, "silero");
        assert_eq!(update.turn_detector, "livekit");
        assert!(update.voice.is_empty() && update.language.is_empty());
        assert_eq!(update.sample_rate, 0);
        assert!(!update.speech_context && !update.include_word_timestamps);
        assert_eq!(update.policy.unwrap().partial_interrupts, Some(false));
    }

    #[test]
    fn session_aliases_do_not_hide_invalid_canonical_values() {
        for payload in [
            json!({"stt_model":42,"input_audio_transcription":{"model":"parakeet"}}),
            json!({"turn_policy":{"partial_interrupts":"no"},"policy":{"partial_interrupts":false}}),
        ] {
            let result = browser_command("session.update", payload, true);
            assert!(matches!(result, Err(Error::Invalid(_))));
        }
    }

    #[test]
    fn existing_browser_turn_policy_and_nested_response_reach_the_core() {
        let update = browser_command(
            "session.update",
            json!({
                "session": {"turn_profile":"browser_default","turn_detector":"livekit",
                    "turn_policy":{"allow_interrupt_while_speaking":false,"vad_min_silence_ms":800}}
            }),
            true,
        )
        .unwrap();
        let ControlCommand::Conversation(Command::SessionUpdate(update)) = update else {
            panic!("wrong command");
        };
        let policy = update.policy.unwrap();
        assert_eq!(policy.allow_interrupt_while_speaking, Some(false));
        assert_eq!(policy.vad_min_silence_ms, Some(800));

        let start = browser_command("response.start", json!({
            "response":{"generationId":"reply-1","output":{"model":"kokoro-tts:v1.0","voice":"af_heart"}}
        }), true).unwrap();
        let ControlCommand::Conversation(Command::ResponseStart(start)) = start else {
            panic!("wrong command");
        };
        assert_eq!(start.generation_id, "reply-1");
        assert_eq!(start.output.unwrap().voice.as_deref(), Some("af_heart"));

        let start = browser_command(
            "response.start",
            json!({"response":{"output":{"params":{"max_new_tokens":512}}}}),
            true,
        )
        .unwrap();
        let ControlCommand::Conversation(Command::ResponseStart(start)) = start else {
            panic!("wrong command");
        };
        let params = start.output.unwrap().params.unwrap();
        assert_eq!(
            crate::grpc::struct_json(params),
            json!({"max_new_tokens":512})
        );
        assert!(browser_command(
            "response.start",
            json!({"response":{"output":{"params":5}}}),
            true
        )
        .is_err());
    }

    #[test]
    fn native_caption_uses_the_same_session_scoped_payload_as_control() {
        let event = Event::TranscriptDone(wire::ConversationTranscriptDone {
            transcript: "Ready.".into(),
            ..Default::default()
        });
        let native = native_event(&event, "rtc_test").unwrap();
        let (name, control) = outgoing(ControlEvent::Conversation(event), "rtc_test");
        assert_eq!(native.event, name);
        assert_eq!(native.payload, control);
        assert_eq!(control["session_id"], "rtc_test");
        assert!(control.get("preview_id").is_none());
        assert!(control.get("words").is_none());
    }

    #[test]
    fn configured_context_and_words_are_exposed_without_changing_protobuf() {
        let (_, payload) = outgoing(
            ControlEvent::SessionConfigured {
                session: wire::ConversationSessionCreated::default(),
                speech_context: true,
                word_timestamps: true,
            },
            "rtc_test",
        );
        assert_eq!(payload["session"]["speech_context"], true);
        assert_eq!(payload["session"]["include_word_timestamps"], true);
        let event = Event::TranscriptDone(wire::ConversationTranscriptDone {
            transcript: "Ready.".into(),
            words: vec![wire::WordTimestamp {
                word: "Ready.".into(),
                start_ms: 10,
                end_ms: 350,
                confidence: None,
            }],
            speech_context: Some(crate::speech_context::Context::failed().into_wire()),
            ..Default::default()
        });
        let native = native_event(&event, "rtc_test").unwrap();
        let (_, payload) = outgoing(ControlEvent::Conversation(event), "rtc_test");
        assert_eq!(payload, native.payload);
        assert_eq!(
            payload["words"],
            json!([{"word":"Ready.","start_ms":10,"end_ms":350}])
        );
        assert_eq!(
            payload["speech_context"],
            json!({
                "schema_version": 2, "status": "failed", "unavailable": ["speaker", "sounds"]
            })
        );
    }

    #[test]
    fn preview_events_are_for_the_agent_not_the_browser_media_channel() {
        let event = Event::TurnPreview(wire::ConversationTurnPreview {
            preview_id: 7,
            transcript: "Ready.".into(),
            ..Default::default()
        });
        assert!(native_event(&event, "rtc_test").is_none());
        let (name, payload) = outgoing(ControlEvent::Conversation(event), "rtc_test");
        assert_eq!(name, "turn.preview");
        assert_eq!(payload["preview_id"], 7);
    }

    #[test]
    fn signaling_errors_carry_a_vox_code_and_the_negotiation_generation() {
        let (name, payload) = outgoing(
            ControlEvent::error(Error::Invalid("Missing RTC offer".into()), true, Some(3)),
            "s1",
        );
        assert_eq!(name, "rtc.signaling_error");
        assert_eq!(
            payload,
            json!({"code":"command_invalid","message":"Missing RTC offer","recoverable":true,"generation":3,"session_id":"s1"})
        );
        let (_, payload) = outgoing(
            ControlEvent::error(Error::Internal("peer failed".into()), false, None),
            "s1",
        );
        assert_eq!(payload["code"], "session_failed");
        assert_eq!(payload["recoverable"], false);
    }

    #[test]
    fn recoverable_signaling_errors_name_who_must_act() {
        for error in [
            Error::Invalid("Missing RTC offer".into()),
            Error::Conflict("Invalid RTC negotiation generation".into()),
        ] {
            let (_, payload) = outgoing(ControlEvent::error(error, true, Some(2)), "s1");
            assert_eq!(payload["code"], "command_invalid");
        }
        for error in [
            Error::Unavailable("RTC peer operation failed".into()),
            Error::Deadline("RTC negotiation timed out".into()),
            Error::Internal("TURN credentials are not configured".into()),
            Error::Busy("Too many pending browser events".into()),
        ] {
            let (_, payload) = outgoing(ControlEvent::error(error, true, Some(2)), "s1");
            assert_eq!(
                (payload["code"].as_str(), payload["recoverable"].as_bool()),
                (Some("command_failed"), Some(true)),
                "{payload}"
            );
        }
    }
}
