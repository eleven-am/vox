use vox_tts::GenerationParams;

use super::*;

const KOKORO: Capabilities = Capabilities {
    model: "kokoro-tts:v1.0",
    sample_rate: 24_000,
    presets: &[
        VoiceInfo {
            id: "reader",
            language: "en-gb",
            gender: Some("female"),
        },
        VoiceInfo {
            id: "lectora",
            language: "es",
            gender: Some("female"),
        },
    ],
    default_voice: Some("reader"),
    reference_voice: false,
};
const CHATTERBOX: Capabilities = Capabilities {
    model: vox_tts::CHATTERBOX_MODEL,
    sample_rate: 24_000,
    presets: &[],
    default_voice: None,
    reference_voice: true,
};

#[test]
fn switching_models_requires_an_appropriate_voice_and_preserves_session_defaults() {
    let catalog = VoiceCatalog {
        kokoro: &KOKORO,
        chatterbox: Some(&CHATTERBOX),
    };
    let default = catalog.select(Model::Kokoro, "", "", "en-gb").unwrap();
    assert_eq!(default.voice, "reader");
    let (_, implicit) = catalog
        .reply(
            &default,
            ConversationResponseOutput {
                model: Some(vox_tts::CHATTERBOX_MODEL.into()),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(implicit.voice, "reference");
    let (selected, effective) = catalog
        .reply(
            &default,
            ConversationResponseOutput {
                model: Some(vox_tts::CHATTERBOX_MODEL.into()),
                voice: Some("reference".into()),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(effective.model, CHATTERBOX.model);
    assert_eq!(effective.voice, "reference");
    assert_eq!(effective.language, "en");
    assert_eq!(
        catalog
            .reply(&selected, ConversationResponseOutput::default())
            .unwrap()
            .1,
        effective
    );
    let (_, effective) = catalog
        .reply(
            &selected,
            ConversationResponseOutput {
                model: Some(KOKORO.model.into()),
                voice: Some("reader".into()),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(Some(effective.voice.as_str()), KOKORO.default_voice);
}

#[test]
fn non_english_voices_default_to_their_language_and_accept_regional_tags() {
    let catalog = VoiceCatalog {
        kokoro: &KOKORO,
        chatterbox: None,
    };
    for requested in ["", "es", "ES-es"] {
        let selected = catalog
            .select(Model::Kokoro, "", "lectora", requested)
            .unwrap();
        assert_eq!(selected.language, "es");
    }
    for requested in ["en", "fr"] {
        assert!(catalog
            .select(Model::Kokoro, "", "lectora", requested)
            .is_err());
    }
}

#[test]
fn reply_params_accept_only_chatterbox_generation_settings_and_are_echoed() {
    let catalog = VoiceCatalog {
        kokoro: &KOKORO,
        chatterbox: Some(&CHATTERBOX),
    };
    let default = catalog.select(Model::Kokoro, "", "", "en").unwrap();
    let reply = |params: serde_json::Value| {
        let serde_json::Value::Object(params) = params else {
            unreachable!()
        };
        catalog.reply(
            &default,
            ConversationResponseOutput {
                model: Some(vox_tts::CHATTERBOX_MODEL.into()),
                params: Some(crate::grpc::json_struct(params).unwrap()),
                ..Default::default()
            },
        )
    };
    let (_, effective) =
        reply(serde_json::json!({"max_new_tokens": 512, "repetition_penalty": 1.5})).unwrap();
    assert_eq!(
        effective.generation,
        GenerationParams {
            max_new_tokens: Some(512),
            repetition_penalty: Some(1.5),
        }
    );
    assert!(matches!(
        reply(serde_json::json!({"temperature": 0.5})),
        Err(Error::Invalid(_))
    ));
    let unknown = serde_json::json!({"temperature": 0.5});
    let serde_json::Value::Object(unknown) = unknown else {
        unreachable!()
    };
    assert!(matches!(generation_params(unknown), Err(Error::Invalid(_))));
    let text = serde_json::json!({"max_new_tokens": "many"});
    let serde_json::Value::Object(text) = text else {
        unreachable!()
    };
    assert!(matches!(generation_params(text), Err(Error::Invalid(_))));
}

#[test]
fn chatterbox_is_rejected_if_its_reference_was_not_configured() {
    let catalog = VoiceCatalog {
        kokoro: &KOKORO,
        chatterbox: None,
    };
    assert!(matches!(
        catalog.select(Model::Kokoro, CHATTERBOX.model, "", ""),
        Err(Error::Unsupported(_))
    ));
    assert!(catalog.select(Model::Kokoro, "", "", "").is_ok());
}

#[test]
fn model_specific_voice_and_language_overrides_are_validated() {
    let catalog = VoiceCatalog {
        kokoro: &KOKORO,
        chatterbox: Some(&CHATTERBOX),
    };
    for tag in ["en-us", "EN-US", "en-GB"] {
        assert_eq!(
            catalog
                .select(Model::Kokoro, KOKORO.model, "", tag)
                .unwrap()
                .language,
            "en-gb"
        );
    }
    assert!(catalog
        .select(Model::Kokoro, KOKORO.model, "", "fr")
        .is_err());
    assert!(catalog
        .select(Model::Kokoro, CHATTERBOX.model, "reader", "en")
        .is_err());
    assert!(catalog
        .select(Model::Kokoro, CHATTERBOX.model, "reference", "fr")
        .is_err());
    for tag in ["en-us", "EN-US", "en"] {
        assert_eq!(
            catalog
                .select(Model::Kokoro, CHATTERBOX.model, "reference", tag)
                .unwrap()
                .language,
            "en"
        );
    }
}
