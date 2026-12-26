//! Speech output formats other than the default WAV.

use crate::client_processes::curl;
use crate::isis;

/// Checks that `speech_url` renders MP3 and raw 16-bit PCM audio.
pub(crate) async fn verify_speech_formats(speech_url: &str) {
    let mp3 = curl([
        "-H",
        &isis::header("POST", speech_url),
        "-H",
        "Content-Type: application/json",
        "-d",
        r#"{"input":"A short MP3 audio clip.","model":"kokoro-tts:v1.0","voice":"af_heart","response_format":"mp3"}"#,
        speech_url,
    ])
    .await;
    assert!(mp3.starts_with(b"ID3") || mp3.starts_with(&[0xff]));
    let pcm = curl([
        "-H",
        &isis::header("POST", speech_url),
        "-H",
        "Content-Type: application/json",
        "-d",
        r#"{"input":"A raw audio clip.","response_format":"pcm"}"#,
        speech_url,
    ])
    .await;
    assert!(pcm.len() > 200 && pcm.len() % 2 == 0 && pcm.iter().any(|byte| *byte != 0));
}
