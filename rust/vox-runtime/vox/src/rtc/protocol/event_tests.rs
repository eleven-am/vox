use serde_json::json;

use super::{native_event, outgoing};
use crate::{
    conversation::Error,
    grpc::wire::{self, converse_server_message::Msg as Event},
    rtc::ControlEvent,
};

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
    let (_, payload) = outgoing(
        ControlEvent::error(Error::Closed("RTC session closed".into()), true, None),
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
