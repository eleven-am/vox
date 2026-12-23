//! The JSON form of conversation events, matching Python Vox's event names.

use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};

use crate::grpc::wire::{self, converse_server_message::Msg as Event};

/// The event name and payload of one conversation event.
pub(super) fn conversation_event(event: Event) -> (&'static str, Value) {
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

/// The `session.created` payload, with the speech context and word timing
/// flags the session was configured with.
pub(super) fn session_created(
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
