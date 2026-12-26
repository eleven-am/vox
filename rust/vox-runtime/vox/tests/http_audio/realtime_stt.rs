//! Realtime speech recognition over the streaming RPC, with and without speech context.

use crate::isis;
use crate::live_call::assert_complete_context;
use crate::transcript_text::normalize;
use crate::EXPECTED;
use vox::grpc::wire;
use vox::grpc::wire::streaming_service_client::StreamingServiceClient;

pub(crate) async fn verify_realtime_stt(
    address: &str,
    pcm: &[u8],
    with_context: bool,
    with_annotation: bool,
) {
    use wire::stream_input::Msg as Input;
    use wire::stream_output::Msg as Output;

    let mut client = StreamingServiceClient::connect(address.to_owned())
        .await
        .unwrap();
    for (model, expected) in [
        ("parakeet:unknown", "Model is not installed"),
        ("kokoro", "Requested model is not an STT model"),
    ] {
        let frame = wire::StreamInput {
            msg: Some(Input::Config(wire::StreamConfig {
                model: model.into(),
                ..Default::default()
            })),
        };
        let mut output = client
            .stream_transcribe(isis::grpc_request(
                "/vox.StreamingService/StreamTranscribe",
                tokio_stream::iter([frame]),
            ))
            .await
            .unwrap()
            .into_inner();
        assert!(
            matches!(output.message().await.unwrap().unwrap().msg, Some(Output::Error(error)) if error.message == expected)
        );
        assert!(output.message().await.unwrap().is_none());
    }
    verify_realtime_input(address, pcm, with_context, with_annotation, false).await;
    verify_realtime_input(address, pcm, false, with_annotation, true).await;
}

async fn verify_realtime_input(
    address: &str,
    pcm: &[u8],
    with_context: bool,
    with_annotation: bool,
    mixed: bool,
) {
    use wire::stream_input::Msg as Input;
    use wire::stream_output::Msg as Output;

    let mut client = StreamingServiceClient::connect(address.to_owned())
        .await
        .unwrap();
    let (sender, receiver) = tokio::sync::mpsc::channel(2);
    sender
        .send(wire::StreamInput {
            msg: Some(Input::Config(wire::StreamConfig {
                sample_rate: 16_000,
                include_word_timestamps: true,
                speech_context: with_context,
                temperature: 0.3,
                ..Default::default()
            })),
        })
        .await
        .unwrap();
    let mut output = client
        .stream_transcribe(isis::grpc_request(
            "/vox.StreamingService/StreamTranscribe",
            tokio_stream::wrappers::ReceiverStream::new(receiver),
        ))
        .await
        .unwrap()
        .into_inner();
    assert!(matches!(
        output.message().await.unwrap().unwrap().msg,
        Some(Output::Ready(_))
    ));
    let feed = async move {
        sender
            .send(wire::StreamInput {
                msg: Some(Input::Audio(wire::AudioFrame {
                    pcm16: vec![0],
                    sample_rate: 16_000,
                })),
            })
            .await
            .unwrap();
        let packet_bytes = if mixed { 32_000 } else { 640 };
        for (index, packet) in pcm.chunks(packet_bytes).enumerate() {
            let frame = realtime_fixture_frame(packet, mixed.then_some(index % 3));
            sender
                .send(wire::StreamInput { msg: Some(frame) })
                .await
                .unwrap();
        }
        sender
            .send(wire::StreamInput {
                msg: Some(Input::EndOfStream(wire::EndOfStream {})),
            })
            .await
            .unwrap();
    };
    let receive = async {
        let mut transcripts = Vec::new();
        let mut frame_errors = 0;
        while let Some(event) = output.message().await.unwrap() {
            match event.msg.unwrap() {
                Output::Transcript(result) => {
                    assert!(!result.is_partial);
                    if with_annotation {
                        assert!(
                            result.topics.iter().any(|topic| topic.contains("country")),
                            "missing streaming topics: {:?}",
                            result.topics
                        );
                    } else {
                        assert!(result.entities.is_empty() && result.topics.is_empty());
                    }
                    assert!(result.end_ms > result.start_ms);
                    assert!(!result.words.is_empty() && !result.segments.is_empty());
                    assert_eq!(result.segments[0].start_ms, 0);
                    assert!(result.words.iter().all(|word| word.start_ms >= 0
                        && word.end_ms >= word.start_ms
                        && word.end_ms <= result.audio_duration_ms as i32));
                    if with_context {
                        assert_complete_context(result.speech_context);
                    } else {
                        assert!(result.speech_context.is_none());
                    }
                    transcripts.push(result.text);
                }
                Output::Error(error) => {
                    assert!(
                        error.message.contains("complete PCM16"),
                        "{}",
                        error.message
                    );
                    frame_errors += 1;
                }
                _ => (),
            }
        }
        assert_eq!(frame_errors, 1);
        assert_eq!(transcripts.len(), 1);
        assert_eq!(normalize(&transcripts.join(" ")), EXPECTED);
    };
    tokio::join!(feed, receive);
}

fn realtime_fixture_frame(packet: &[u8], mixed: Option<usize>) -> wire::stream_input::Msg {
    use wire::stream_input::Msg;
    match mixed {
        Some(0) => {
            let mut wav = std::io::Cursor::new(Vec::new());
            let mut writer = hound::WavWriter::new(
                &mut wav,
                hound::WavSpec {
                    channels: 1,
                    sample_rate: 16_000,
                    bits_per_sample: 16,
                    sample_format: hound::SampleFormat::Int,
                },
            )
            .unwrap();
            for sample in packet.as_chunks::<2>().0 {
                writer
                    .write_sample(i16::from_le_bytes([sample[0], sample[1]]))
                    .unwrap();
            }
            writer.finalize().unwrap();
            Msg::EncodedAudio(wire::EncodedAudioFrame {
                data: wav.into_inner(),
                format: "wav".into(),
            })
        }
        Some(1) => Msg::Audio(wire::AudioFrame {
            pcm16: packet
                .as_chunks::<2>()
                .0
                .iter()
                .flat_map(|sample| {
                    [
                        sample[0], sample[1], sample[0], sample[1], sample[0], sample[1],
                    ]
                })
                .collect(),
            sample_rate: 48_000,
        }),
        _ => Msg::Audio(wire::AudioFrame {
            pcm16: packet.to_vec(),
            sample_rate: 16_000,
        }),
    }
}
