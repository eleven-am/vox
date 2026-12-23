use serde_json::json;

use super::browser_command;
use crate::{
    conversation::Error, grpc::wire::converse_client_message::Msg as Command, rtc::ControlCommand,
};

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
