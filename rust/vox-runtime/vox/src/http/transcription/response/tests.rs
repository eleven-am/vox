use axum::http::StatusCode;

use super::AudioFormat;

#[tokio::test]
async fn vtt_returns_webvtt_with_a_utf8_content_type() {
    let transcript = timed_transcript();
    let response = AudioFormat::Vtt.respond(transcript);
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()["content-type"],
        "text/vtt; charset=utf-8"
    );
    let bytes = axum::body::to_bytes(response.into_body(), 1024)
        .await
        .unwrap();
    assert_eq!(bytes, "WEBVTT\n\n00:00:01.000 --> 00:00:01.500\nHello\n\n");
}

fn timed_transcript() -> crate::speech::DetailedTranscript {
    let rate = u64::from(vox_stt::SAMPLE_RATE);
    crate::speech::DetailedTranscript {
        text: "Hello".into(),
        segments: vec![vox_stt::TranscriptSegment {
            text: "Hello".into(),
            start_sample: 0,
            end_sample: 2 * rate,
            words: vec![vox_stt::TranscriptWord {
                text: "Hello".into(),
                start_sample: rate,
                end_sample: rate + rate / 2,
            }],
        }],
        language: None,
        duration_samples: 2 * rate,
        processing_ms: 0,
        speech_context: None,
    }
}

#[tokio::test]
async fn vtt_refuses_an_untimed_segment() {
    let mut transcript = timed_transcript();
    transcript.segments[0].words.clear();
    let response = AudioFormat::Vtt.respond(transcript);
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
}
