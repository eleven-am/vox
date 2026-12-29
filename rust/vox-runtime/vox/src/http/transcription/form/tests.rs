use super::*;

use axum::{body::Body, extract::FromRequest};
use std::io::Read;

async fn multipart(parts: &str) -> Multipart {
    let body = format!("{parts}--vox--\r\n");
    let request = axum::http::Request::builder()
        .header("content-type", "multipart/form-data; boundary=vox")
        .body(Body::from(body))
        .unwrap();
    Multipart::from_request(request, &()).await.unwrap()
}

const FILE: &str = "--vox\r\nContent-Disposition: form-data; name=\"file\"; filename=\"talk.m4a\"\r\n\r\nhello\r\n";

#[tokio::test]
async fn multipart_accepts_model_and_format_after_the_file_and_returns_an_owned_seekable_file() {
    let parts = format!(
        "{FILE}--vox\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nparakeet-stt:tdt-0.6b-v3\r\n\
        --vox\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\ntext\r\n"
    );
    let mut upload = read_upload(multipart(&parts).await, 5).await.unwrap();
    assert!(matches!(upload.format, AudioFormat::Text));
    assert_eq!(upload.recording.model, "parakeet-stt:tdt-0.6b-v3");
    std::io::Seek::rewind(&mut upload.recording.file).unwrap();
    let mut bytes = Vec::new();
    upload.recording.file.read_to_end(&mut bytes).unwrap();
    assert_eq!(bytes, b"hello");
}

#[tokio::test]
async fn file_limit_applies_before_decode_and_duplicate_files_are_rejected() {
    let oversized = read_upload(multipart(FILE).await, 4).await.err().unwrap();
    assert_eq!(oversized.status, StatusCode::PAYLOAD_TOO_LARGE);
    let duplicate = format!("{FILE}{FILE}");
    let error = read_upload(multipart(&duplicate).await, 5)
        .await
        .err()
        .unwrap();
    assert_eq!(error.status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn openai_fields_this_engine_does_not_use_are_ignored_but_duplicates_are_not() {
    let parts = format!(
        "{FILE}--vox\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nVox\r\n\
        --vox\r\nContent-Disposition: form-data; name=\"include[]\"\r\n\r\nlogprobs\r\n\
        --vox\r\nContent-Disposition: form-data; name=\"chunking_strategy\"\r\n\r\nauto\r\n"
    );
    let upload = read_upload(multipart(&parts).await, 5).await.unwrap();
    assert!(matches!(upload.format, AudioFormat::Json));

    let model = "--vox\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nparakeet\r\n";
    let duplicate = format!("{FILE}{model}{model}");
    let error = read_upload(multipart(&duplicate).await, 5)
        .await
        .err()
        .unwrap();
    assert_eq!(error.status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn verbose_transcription_accepts_repeated_and_array_timestamp_options() {
    let parts = format!(
        "{FILE}--vox\r\nContent-Disposition: form-data; name=\"timestamp_granularities[]\"\r\n\r\nword\r\n\
        --vox\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n\
        --vox\r\nContent-Disposition: form-data; name=\"temperature\"\r\n\r\n0.3\r\n\
        --vox\r\nContent-Disposition: form-data; name=\"timestamp_granularities\"\r\n\r\n[\"segment\"]\r\n"
    );
    let upload = read_upload(multipart(&parts).await, 5).await.unwrap();
    assert!(upload.recording.word_timestamps);
    assert!(upload.format.timings().segments);
    assert_eq!(upload.recording.temperature, 0.3);
}

#[tokio::test]
async fn verbose_defaults_to_segments_but_plain_json_does_not_request_timings() {
    let verbose = format!(
        "{FILE}--vox\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n"
    );
    let upload = read_upload(multipart(&verbose).await, 5).await.unwrap();
    assert!(upload.format.timings().segments);
    assert!(!upload.recording.word_timestamps);
    let json = format!(
        "{FILE}--vox\r\nContent-Disposition: form-data; name=\"timestamp_granularities[]\"\r\n\r\nword\r\n"
    );
    let upload = read_upload(multipart(&json).await, 5).await.unwrap();
    assert!(matches!(upload.format, AudioFormat::Json));
    assert!(!upload.format.timings().segments);
    assert!(!upload.recording.word_timestamps);
}

#[tokio::test]
async fn speech_context_requires_structured_json_and_defaults_off() {
    let upload = read_upload(multipart(FILE).await, 5).await.unwrap();
    assert!(!upload.recording.speech_context);
    let context = format!(
        "{FILE}--vox\r\nContent-Disposition: form-data; name=\"speech_context\"\r\n\r\ntrue\r\n"
    );
    let upload = read_upload(multipart(&context).await, 5).await.unwrap();
    assert!(upload.recording.speech_context);
    let text = format!(
        "{context}--vox\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\ntext\r\n"
    );
    let error = read_upload(multipart(&text).await, 5).await.err().unwrap();
    assert_eq!(error.status, StatusCode::BAD_REQUEST);
    let serialized = serde_json::to_value(crate::speech::Transcript {
        text: "One sentence.".into(),
        speech_context: None,
    })
    .unwrap();
    assert_eq!(serialized, serde_json::json!({"text":"One sentence."}));
}

#[tokio::test]
async fn streaming_is_rejected_before_a_later_oversized_file_is_read() {
    let stream = "--vox\r\nContent-Disposition: form-data; name=\"stream\"\r\n\r\ntrue\r\n";
    let error = read_upload(multipart(&format!("{stream}{FILE}")).await, 4)
        .await
        .err()
        .unwrap();
    assert_eq!(error.status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn an_invalid_temperature_is_reported_before_a_later_duplicate_field() {
    let temperature =
        "--vox\r\nContent-Disposition: form-data; name=\"temperature\"\r\n\r\nabc\r\n";
    let model = "--vox\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nparakeet\r\n";
    let error = read_upload(
        multipart(&format!("{FILE}{temperature}{model}{model}")).await,
        5,
    )
    .await
    .err()
    .unwrap();
    assert!(format!("{error:?}").contains("Invalid transcription temperature"));
}

fn subtitle_form(format: &str) -> String {
    format!("{FILE}--vox\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\n{format}\r\n")
}

#[tokio::test]
async fn vtt_always_requests_both_segments_and_words() {
    for name in ["", "segment", "word"] {
        let parts = format!("{}--vox\r\nContent-Disposition: form-data; name=\"timestamp_granularities[]\"\r\n\r\n{name}\r\n", subtitle_form("vtt"));
        let upload = read_upload(multipart(&parts).await, 5).await.unwrap();
        assert!(
            upload.format.timings().segments,
            "granularity {name:?} lost segments"
        );
        assert!(
            upload.recording.word_timestamps,
            "granularity {name:?} lost words"
        );
    }
}

#[tokio::test]
async fn vtt_refuses_speech_context() {
    let parts = format!(
        "{}--vox\r\nContent-Disposition: form-data; name=\"speech_context\"\r\n\r\ntrue\r\n",
        subtitle_form("vtt")
    );
    let error = read_upload(multipart(&parts).await, 5).await.err().unwrap();
    assert_eq!(error.status, StatusCode::BAD_REQUEST);
    assert!(
        format!("{error:?}").contains("speech_context requires"),
        "unexpected VTT refusal: {error:?}"
    );
}

#[tokio::test]
async fn srt_refusal_lists_the_supported_formats() {
    use axum::response::IntoResponse;
    let error = read_upload(multipart(&subtitle_form("srt")).await, 5)
        .await
        .err()
        .unwrap();
    assert_eq!(error.status, StatusCode::BAD_REQUEST);
    let bytes = axum::body::to_bytes(error.into_response().into_body(), 1024)
        .await
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        body["detail"],
        "Supported transcription formats are json, text, verbose_json, and vtt"
    );
}

#[tokio::test]
async fn vtt_upload_returns_webvtt_with_a_utf8_content_type() {
    let upload = read_upload(multipart(&subtitle_form("vtt")).await, 5)
        .await
        .unwrap();
    let transcript = timed_transcript();
    let response = upload.format.respond(transcript);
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
    crate::speech::DetailedTranscript {
        text: "Hello".into(),
        missing_word_durations: false,
        segments: vec![vox_stt::TranscriptSegment {
            text: "Hello".into(),
            start_sample: 0,
            end_sample: 32000,
            words: vec![vox_stt::TranscriptWord {
                text: "Hello".into(),
                start_sample: 16000,
                end_sample: 24000,
            }],
        }],
        language: None,
        duration_samples: 32000,
        processing_ms: 0,
        speech_context: None,
    }
}

#[tokio::test]
async fn vtt_refuses_word_ends_derived_from_offsets_without_durations() {
    let upload = read_upload(multipart(&subtitle_form("vtt")).await, 5)
        .await
        .unwrap();
    let mut transcript = timed_transcript();
    transcript.missing_word_durations = true;
    let response = upload.format.respond(transcript);
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
}
