//! Synthesis, transcription and streaming RPCs, with their authentication and error contracts.

use crate::live_call::assert_complete_context;
use crate::transcript_text::normalize;
use crate::{isis, EXPECTED, UPLOAD_BYTES};
use vox::grpc::wire;
use vox::grpc::wire::synthesis_service_client::SynthesisServiceClient;
use vox::grpc::wire::transcription_service_client::TranscriptionServiceClient;

pub(crate) async fn verify_audio_rpcs(
    address: &str,
    fixture: &std::path::Path,
    with_context: bool,
    with_annotation: bool,
) {
    let mut stt = TranscriptionServiceClient::connect(address.to_owned())
        .await
        .unwrap();
    let too_large = || wire::TranscribeRequest {
        audio: vec![0; UPLOAD_BYTES + 1],
        ..Default::default()
    };
    assert_eq!(
        stt.transcribe(too_large()).await.unwrap_err().code(),
        tonic::Code::Unauthenticated
    );
    assert_eq!(
        stt.transcribe(isis::grpc_request(
            "/vox.TranscriptionService/Transcribe",
            too_large()
        ))
        .await
        .unwrap_err()
        .code(),
        tonic::Code::InvalidArgument
    );
    for _ in 0..2 {
        let transport_reject = wire::TranscribeRequest {
            audio: vec![0; UPLOAD_BYTES + 128 * 1024],
            ..Default::default()
        };
        assert_eq!(
            stt.transcribe(isis::grpc_request(
                "/vox.TranscriptionService/Transcribe",
                transport_reject
            ))
            .await
            .unwrap_err()
            .code(),
            tonic::Code::OutOfRange
        );
    }
    let audio = tokio::fs::read(fixture).await.unwrap();
    for (model, expected) in [
        ("parakeet-stt:unknown", tonic::Code::NotFound),
        ("kokoro", tonic::Code::InvalidArgument),
    ] {
        let error = stt
            .transcribe(isis::grpc_request(
                "/vox.TranscriptionService/Transcribe",
                wire::TranscribeRequest {
                    audio: audio.clone(),
                    model: model.into(),
                    ..Default::default()
                },
            ))
            .await
            .unwrap_err();
        assert_eq!(error.code(), expected, "{model}: {error}");
    }
    let transcript = stt
        .transcribe(isis::grpc_request(
            "/vox.TranscriptionService/Transcribe",
            wire::TranscribeRequest {
                audio,
                language: "en".into(),
                model: "parakeet".into(),
                format_hint: "wav".into(),
                temperature: 0.3,
                word_timestamps: true,
                speech_context: with_context,
            },
        ))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(normalize(&transcript.text), EXPECTED);
    assert!(transcript.duration_ms > 0);
    assert!(!transcript.segments.is_empty());
    assert_eq!(transcript.language, "en");
    let words: Vec<_> = transcript
        .segments
        .iter()
        .flat_map(|segment| &segment.words)
        .collect();
    let aligned = words
        .iter()
        .map(|word| word.word.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    assert_eq!(normalize(&aligned), EXPECTED);
    assert!(words.iter().all(|word| word.start_ms >= 0
        && word.end_ms >= word.start_ms
        && word.end_ms <= transcript.duration_ms));
    assert!(words
        .windows(2)
        .all(|pair| pair[0].end_ms <= pair[1].start_ms));
    assert!(words.iter().any(|word| word.end_ms > word.start_ms));
    if with_annotation {
        assert!(transcript
            .topics
            .iter()
            .any(|topic| topic.contains("country")));
    } else {
        assert!(transcript.topics.is_empty());
        assert!(transcript.entities.is_empty());
    }
    if with_context {
        assert_complete_context(transcript.speech_context);
    } else {
        assert!(transcript.speech_context.is_none());
    }
    let annotation = stt
        .annotate(isis::grpc_request(
            "/vox.TranscriptionService/Annotate",
            wire::AnnotateRequest {
                text: "Paris is in France. Email me at contact@example.com.".into(),
                language: "en".into(),
            },
        ))
        .await;
    if with_annotation {
        let annotation = annotation.unwrap().into_inner();
        assert!(annotation
            .entities
            .iter()
            .any(|entity| entity.r#type == "LOCATION" && entity.text == "Paris"));
        assert!(annotation
            .entities
            .iter()
            .any(|entity| entity.r#type == "EMAIL" && entity.text == "contact@example.com"));
    } else {
        assert_eq!(annotation.unwrap_err().code(), tonic::Code::Unavailable);
    }

    let mut tts = SynthesisServiceClient::connect(address.to_owned())
        .await
        .unwrap();
    for (model, expected) in [
        ("kokoro:v2", tonic::Code::NotFound),
        ("chatterbox", tonic::Code::NotFound),
        ("parakeet", tonic::Code::InvalidArgument),
    ] {
        let result = tts
            .synthesize(isis::grpc_request(
                "/vox.SynthesisService/Synthesize",
                wire::SynthesizeRequest {
                    input: "Hello.".into(),
                    model: model.into(),
                    ..Default::default()
                },
            ))
            .await;
        let error = match result {
            Err(error) => error,
            Ok(_) => panic!("Invalid synthesis model was accepted: {model}"),
        };
        assert_eq!(error.code(), expected, "{model}: {error}");
        let error = tts
            .list_voices(isis::grpc_request(
                "/vox.SynthesisService/ListVoices",
                wire::ListVoicesRequest {
                    model: model.into(),
                },
            ))
            .await
            .unwrap_err();
        assert_eq!(error.code(), expected, "{model}: {error}");
    }
    for (filter, expected_model) in [("kokoro-tts:v1.0", ""), ("", "kokoro-tts:v1.0")] {
        let response = tts
            .list_voices(isis::grpc_request(
                "/vox.SynthesisService/ListVoices",
                wire::ListVoicesRequest {
                    model: filter.into(),
                },
            ))
            .await
            .unwrap()
            .into_inner();
        let preset = response
            .voices
            .iter()
            .find(|voice| voice.id == "af_heart")
            .expect("af_heart missing from gRPC voice discovery");
        assert_eq!(preset.model, expected_model);
        assert!(!preset.is_cloned);
    }
    let mut audio = tts
        .synthesize(isis::grpc_request(
            "/vox.SynthesisService/Synthesize",
            wire::SynthesizeRequest {
                input: "This is a streamed synthesis check.".into(),
                ..Default::default()
            },
        ))
        .await
        .unwrap()
        .into_inner();
    let mut completed = false;
    let mut samples = 0;
    while let Some(chunk) = audio.message().await.unwrap() {
        assert!(!completed, "received audio after the final chunk");
        assert_eq!(chunk.sample_rate, 24_000);
        assert_eq!(chunk.audio.len() % 4, 0);
        samples += chunk.audio.len() / 4;
        completed = chunk.is_final;
    }
    assert!(completed && samples > 0);
}
