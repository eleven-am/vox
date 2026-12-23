use super::{
    phonemes::{pieces, validate_frontend},
    presets::{speaker, VOICES},
    *,
};
use crate::{Error, Request, Synthesizer, Voice};

#[tokio::test]
async fn packaged_frontend_handles_both_dialects() {
    validate_frontend().await.unwrap();
    let question = pieces("Can Kokoro say 3.14?", 3, "en-us", 1.0)
        .await
        .unwrap();
    assert!(question.last().unwrap().phonemes.ends_with('?'));
}

#[tokio::test]
async fn a_rejection_carries_the_worker_reason_unchanged() {
    use std::os::unix::fs::PermissionsExt;
    let directory = tempfile::tempdir().unwrap();
    let worker = directory.path().join("worker");
    std::fs::write(
        &worker,
        r#"#!/bin/sh
printf 'vox: cuda startup complete\n' >&2
printf '{"status":"ready"}\n'
while IFS= read -r request; do
printf '{"status":"rejected","reason":"Kokoro returned no audio"}\n'
done
"#,
    )
    .unwrap();
    std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o700)).unwrap();
    let kokoro = Kokoro::load(KokoroConfig {
        cuda_worker: worker,
        model_directory: directory.path().into(),
        cuda_device: 0,
    })
    .await
    .unwrap();
    let piece = KokoroPiece {
        speaker: 3,
        speed: 1.0,
        phonemes: "həlˈoʊ".into(),
    };
    let Err(Error::Rejected(reason)) = kokoro.synthesize(piece).await else {
        panic!("expected a rejection");
    };
    assert_eq!(reason, "Kokoro returned no audio");
}

#[test]
fn default_and_named_voices_use_pinned_speaker_ids() {
    let mut request = Request {
        usage: crate::Usage::Reply,
        voice: Voice::Default,
        speed: 1.0,
        language: None,
        generation: Default::default(),
    };
    assert_eq!(speaker(&request).unwrap(), (3, "en-us"));
    request.voice = Voice::Preset("bf_emma".into());
    assert_eq!(speaker(&request).unwrap(), (21, "en-gb"));
    request.language = Some("fr".into());
    assert!(matches!(speaker(&request), Err(Error::Unsupported(_))));
    request.voice = Voice::Preset("ff_siwis".into());
    assert_eq!(speaker(&request).unwrap(), (30, "fr-fr"));
    request.voice = Voice::Preset("pm_santa".into());
    request.language = Some("pt".into());
    assert_eq!(speaker(&request).unwrap(), (44, "pt-br"));
    request.language = Some("en".into());
    assert!(matches!(speaker(&request), Err(Error::Unsupported(_))));
}

#[test]
fn regional_tags_of_a_voice_language_are_accepted() {
    let request = Request {
        usage: crate::Usage::Reply,
        voice: Voice::Preset("pm_santa".into()),
        speed: 1.0,
        language: Some("pt-BR".into()),
        generation: Default::default(),
    };
    assert_eq!(speaker(&request).unwrap(), (44, "pt-br"));
}

#[test]
fn non_english_presets_are_listed_with_python_language_codes() {
    let listed = |language: &str| {
        VOICES
            .iter()
            .filter(|voice| voice.language == language)
            .count()
    };
    assert_eq!(["es", "fr", "hi", "it", "pt"].map(listed), [2, 1, 4, 2, 3]);
    assert_eq!(VOICES.len(), 40);
}
