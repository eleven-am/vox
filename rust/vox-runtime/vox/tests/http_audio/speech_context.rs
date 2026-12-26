//! Speech context on HTTP transcriptions, for a short clip and for a
//! recording longer than the former 30-second context limit.

use std::path::Path;

use crate::client_processes::curl;
use crate::transcript_text::normalize;
use crate::{isis, EXPECTED};

/// Checks that transcribing the `fixture` clip with speech context returns
/// its text and a complete schema-2 context.
pub(crate) async fn verify_speech_context(base_url: &str, fixture: &Path) {
    let endpoint = format!("{base_url}/v1/audio/transcriptions");
    let file = format!("file=@{}", fixture.display());
    let context = curl([
        "-H",
        &isis::header("POST", &endpoint),
        "-F",
        &file,
        "-F",
        "speech_context=true",
        &endpoint,
    ])
    .await;
    let payload: serde_json::Value = serde_json::from_slice(&context).unwrap();
    assert_eq!(normalize(payload["text"].as_str().unwrap()), EXPECTED);
    assert_eq!(payload["speech_context"]["schema_version"], 2);
    assert_eq!(payload["speech_context"]["status"], "complete");
}

/// Checks that the `long_audio` recording, the fixture looped past 30
/// seconds, is transcribed whole and has context spans after 30 seconds.
pub(crate) async fn verify_long_speech_context(base_url: &str, long_audio: &Path) {
    let endpoint = format!("{base_url}/v1/audio/transcriptions");
    let file = format!("file=@{}", long_audio.display());
    let response = curl([
        "-H",
        &isis::header("POST", &endpoint),
        "-F",
        &file,
        "-F",
        "speech_context=true",
        &endpoint,
    ])
    .await;
    let payload: serde_json::Value = serde_json::from_slice(&response).unwrap();
    assert!(
        normalize(payload["text"].as_str().unwrap())
            .matches(EXPECTED)
            .count()
            >= 2
    );
    assert_eq!(payload["speech_context"]["schema_version"], 2);
    assert_eq!(payload["speech_context"]["status"], "complete");
    let context = &payload["speech_context"];
    assert!(
        ["emotions", "vocal", "sounds"].iter().any(|track| {
            context[*track].as_array().is_some_and(|spans| {
                spans
                    .iter()
                    .any(|span| span["end_ms"].as_u64().is_some_and(|end| end > 30_000))
            })
        }),
        "no context segment extends past the former 30-second limit"
    );
}
