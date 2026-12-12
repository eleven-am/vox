use base64::{engine::general_purpose::STANDARD, Engine};
use serde::Deserialize;
use serde_json::{json, Value};
use tonic::Status;
use webrtc::peer_connection::RTCIceCandidateInit;

use super::{ControlCommand, ControlEvent};
use crate::grpc::wire::{
    self, converse_client_message::Msg as Command, converse_server_message::Msg as Event,
};

pub(super) fn browser_command(
    name: &str,
    payload: Value,
    media: bool,
) -> Result<ControlCommand, Status> {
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

fn conversation_command(name: &str, payload: Value, media: bool) -> Result<Command, Status> {
    match name {
        "session.update" => {
            let mut raw = payload.get("session").cloned().unwrap_or(payload);
            promote_session_model(&mut raw, "stt_model", "input_audio_transcription");
            promote_session_model(&mut raw, "tts_model", "output_audio_generation");
            let body: Session = parse(raw)?;
            Ok(Command::SessionUpdate(wire::ConversationSessionUpdate {
                stt_model: body.stt_model,
                tts_model: body.tts_model,
                voice: body.voice,
                language: body.language,
                sample_rate: body.sample_rate,
                turn_profile: body.turn_profile,
                turn_detector: body.turn_detector,
                vad_backend: body.vad_backend,
                turn_previews: body.turn_previews,
                include_word_timestamps: body.include_word_timestamps,
                speech_context: body.speech_context,
                policy: body.policy.map(Into::into),
            }))
        }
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
            let body = reply(payload)?;
            Ok(Command::ResponseStart(wire::ConversationResponseStart {
                generation_id: body.generation_id,
                supersedes_generation_id: body.supersedes_generation_id,
                allow_interruptions: body.allow_interruptions,
                output: body.output.map(Output::wire).transpose()?,
            }))
        }
        "response.delta" => {
            let body = reply(payload)?;
            Ok(Command::ResponseDelta(wire::ConversationResponseDelta {
                generation_id: body.generation_id,
                delta: body.delta.or(body.text).unwrap_or_default(),
                allow_interruptions: body.allow_interruptions,
            }))
        }
        "response.commit" => Ok(Command::ResponseCommit(wire::ConversationResponseCommit {
            generation_id: reply(payload)?.generation_id,
        })),
        "response.cancel" => Ok(Command::ResponseCancel(wire::ConversationResponseCancel {
            generation_id: reply(payload)?.generation_id,
        })),
        "response.replace_text" => {
            let body = reply(payload)?;
            Ok(Command::ResponseReplaceText(
                wire::ConversationResponseReplaceText {
                    text: body.text.or(body.delta).unwrap_or_default(),
                    allow_interruptions: body.allow_interruptions,
                },
            ))
        }
        _ => Err(invalid("Unknown conversation command")),
    }
}

fn reply(mut payload: Value) -> Result<Reply, Status> {
    if let Some(fields) = payload.as_object_mut() {
        if let Some(Value::Object(response)) = fields.remove("response") {
            for (field, value) in response {
                if field == "generationId" {
                    fields.remove("generation_id");
                } else if field == "generation_id" {
                    fields.remove("generationId");
                }
                fields.insert(field, value);
            }
        }
    }
    let mut reply: Reply = parse(payload)?;
    reply.generation_id = reply.generation_id.trim().into();
    Ok(reply)
}

fn promote_session_model(payload: &mut Value, field: &str, section: &str) {
    let Some(fields) = payload.as_object_mut() else {
        return;
    };
    if fields.contains_key(field) || fields.contains_key(&format!("{section}.model")) {
        return;
    }
    if let Some(model) = fields
        .get(section)
        .and_then(|value| value.get("model"))
        .cloned()
    {
        fields.insert(field.into(), model);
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
    #[serde(alias = "input_audio_transcription.model")]
    stt_model: String,
    #[serde(alias = "output_audio_generation.model")]
    tts_model: String,
    voice: String,
    language: String,
    sample_rate: u32,
    #[serde(alias = "profile")]
    turn_profile: String,
    #[serde(alias = "eou_model")]
    turn_detector: String,
    #[serde(alias = "vad")]
    vad_backend: String,
    turn_previews: bool,
    include_word_timestamps: bool,
    speech_context: bool,
    #[serde(rename = "turn_policy", alias = "policy")]
    policy: Option<Policy>,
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
#[derive(Deserialize, Default)]
#[serde(default)]
struct Reply {
    #[serde(alias = "generationId")]
    generation_id: String,
    #[serde(alias = "supersedesGenerationId")]
    supersedes_generation_id: String,
    allow_interruptions: Option<bool>,
    output: Option<Output>,
    delta: Option<String>,
    text: Option<String>,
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
    fn wire(self) -> Result<wire::ConversationResponseOutput, Status> {
        if self.params.is_some_and(|params| !params.is_empty()) {
            return Err(invalid("Synthesis parameters are not supported"));
        }
        Ok(wire::ConversationResponseOutput {
            model: self.model,
            voice: self.voice,
            language: self.language,
            speed: self.speed,
            params: None,
        })
    }
}

fn parse<T: serde::de::DeserializeOwned>(payload: Value) -> Result<T, Status> {
    serde_json::from_value(payload).map_err(|_| invalid("Invalid conversation payload"))
}

fn invalid(message: &'static str) -> Status {
    Status::invalid_argument(message)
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
        } => (
            "rtc.signaling_error",
            json!({"code":code,"message":message,"recoverable":recoverable}),
        ),
        ControlEvent::Disconnected(reason) => ("rtc.client.disconnected", json!({"reason":reason})),
        ControlEvent::Closed(reason) => ("rtc.session.closed", json!({"reason":reason})),
        ControlEvent::FromBrowser(event) => (
            "browser.event",
            json!({"event":event.event,"payload":event.payload}),
        ),
        ControlEvent::Conversation(event) => conversation_event(event),
        ControlEvent::SessionConfigured(session, context) => {
            ("session.created", session_created(session, context))
        }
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
        Event::SessionCreated(session) => ("session.created", session_created(session, false)),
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
                payload["speech_context"] = crate::speech_context::wire_json(context);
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
            json!({"response_id":e.response_id,"generation_id":nonempty(e.generation_id),"supersedes_generation_id":nonempty(e.supersedes_generation_id),"output":e.output.map(|o|json!({"model":o.model,"voice":o.voice,"language":o.language,"speed":o.speed}))}),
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

fn session_created(session: wire::ConversationSessionCreated, speech_context: bool) -> Value {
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
            "include_word_timestamps": false,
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
    }

    #[test]
    fn configured_context_is_exposed_to_the_sdk_without_changing_protobuf() {
        let (_, payload) = outgoing(
            ControlEvent::SessionConfigured(wire::ConversationSessionCreated::default(), true),
            "rtc_test",
        );
        assert_eq!(payload["session"]["speech_context"], true);
        let event = Event::TranscriptDone(wire::ConversationTranscriptDone {
            transcript: "Ready.".into(),
            speech_context: Some(crate::speech_context::Context::failed().into_wire()),
            ..Default::default()
        });
        let (_, payload) = outgoing(ControlEvent::Conversation(event), "rtc_test");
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
}
