//! A live conversation call that speaks to Vox and checks its replies.

use crate::isis;
use crate::transcript_text::normalize;
use crate::EXPECTED;
use std::time::Duration;
use tokio::sync::mpsc;
use vox::grpc::wire;
use vox::grpc::wire::conversation_service_client::ConversationServiceClient;
use vox::grpc::wire::converse_client_message::Msg as Client;
use vox::grpc::wire::converse_server_message::Msg as Server;

pub(crate) struct LiveCall {
    pub(crate) sender: mpsc::Sender<wire::ConverseClientMessage>,
    pub(crate) reply: tonic::Streaming<wire::ConverseServerMessage>,
    pub(crate) with_context: bool,
}

impl LiveCall {
    pub(crate) async fn open(address: String, with_context: bool) -> Self {
        let mut client = ConversationServiceClient::connect(address).await.unwrap();
        let (sender, receiver) = mpsc::channel(2);
        sender
            .send(wire::ConverseClientMessage {
                msg: Some(Client::SessionUpdate(wire::ConversationSessionUpdate {
                    stt_model: "parakeet".into(),
                    tts_model: "kokoro".into(),
                    language: "en-gb".into(),
                    voice: "bf_emma".into(),
                    sample_rate: 16_000,
                    turn_previews: true,
                    speech_context: with_context,
                    include_word_timestamps: true,
                    ..Default::default()
                })),
            })
            .await
            .unwrap();
        let request = isis::grpc_request(
            "/vox.ConversationService/Converse",
            tokio_stream::wrappers::ReceiverStream::new(receiver),
        );
        let mut reply = client.converse(request).await.unwrap().into_inner();
        let event = reply.message().await.unwrap().unwrap();
        assert!(
            matches!(event.msg, Some(Server::SessionCreated(event)) if event.turn_previews
            && event.stt_model == "parakeet-stt:tdt-0.6b-v3" && event.tts_model == "kokoro-tts:v1.0"
            && event.language == "en-gb")
        );
        Self {
            sender,
            reply,
            with_context,
        }
    }

    pub(crate) async fn final_transcript(&mut self, pcm: &[u8], require_annotation: bool) {
        let Self {
            sender,
            reply,
            with_context,
        } = self;
        let with_context = *with_context;
        let send_audio = async {
            let trailing = vec![0; 16_000 * 2 * 5];
            let mut clock = tokio::time::interval(Duration::from_millis(20));
            for packet in pcm.chunks(640).chain(trailing.chunks(640)) {
                clock.tick().await;
                send(
                    sender,
                    Client::AudioAppend(wire::ConversationAudioAppend {
                        pcm16: packet.to_vec(),
                        sample_rate: 16_000,
                    }),
                )
                .await;
            }
        };
        let final_text = async {
            loop {
                match reply.message().await.unwrap().unwrap().msg.unwrap() {
                    Server::TranscriptDone(event) => {
                        assert_eq!(event.language, "en-gb");
                        if require_annotation {
                            assert!(
                                event.topics.iter().any(|topic| topic.contains("country")),
                                "missing live topics: {:?}",
                                event.topics
                            );
                        }
                        let aligned = event
                            .words
                            .iter()
                            .map(|word| word.word.as_str())
                            .collect::<Vec<_>>()
                            .join(" ");
                        assert_eq!(normalize(&aligned), EXPECTED);
                        assert!(event.words.iter().all(|word| {
                            i64::from(word.start_ms) >= i64::from(event.start_ms)
                                && word.end_ms >= word.start_ms
                                && i64::from(word.end_ms) <= i64::from(event.end_ms)
                        }));
                        assert!(event
                            .words
                            .windows(2)
                            .all(|pair| pair[0].end_ms <= pair[1].start_ms));
                        if with_context {
                            assert_complete_context(event.speech_context);
                        } else {
                            assert!(event.speech_context.is_none());
                        }
                        break event.transcript;
                    }
                    Server::Error(error) => panic!("{}: {}", error.code, error.message),
                    _ => (),
                }
            }
        };
        let ((), final_text) = tokio::join!(send_audio, final_text);
        assert_eq!(normalize(&final_text), EXPECTED);
    }

    pub(crate) async fn exchange(&mut self, pcm: &[u8]) {
        self.final_transcript(pcm, false).await;
        let Self { sender, reply, .. } = self;
        let generation_id = "http-overlap".to_owned();
        send(
            sender,
            Client::ResponseStart(wire::ConversationResponseStart {
                generation_id: generation_id.clone(),
                output: Some(wire::ConversationResponseOutput {
                    model: Some("kokoro".into()),
                    voice: Some("af_heart".into()),
                    language: Some("en-us".into()),
                    ..Default::default()
                }),
                ..Default::default()
            }),
        )
        .await;
        send(
            sender,
            Client::ResponseDelta(wire::ConversationResponseDelta {
                generation_id: generation_id.clone(),
                delta: "This reply came through the live gRPC listener!".into(),
                ..Default::default()
            }),
        )
        .await;
        let invalid_replacements = [
            ("missing-replacement", "kokoro:v2", "Model is not installed"),
            (
                "wrong-kind-replacement",
                "parakeet",
                "Requested model is not a TTS model",
            ),
        ];
        let mut response_id = None;
        let mut received_audio = false;
        let mut rejected = 0;
        let mut continued_audio = false;
        loop {
            match reply.message().await.unwrap().unwrap().msg.unwrap() {
                Server::ResponseCreated(event) => {
                    assert_eq!(event.generation_id, generation_id);
                    let output = event
                        .output
                        .as_ref()
                        .expect("missing effective response output");
                    assert_eq!(output.model.as_deref(), Some("kokoro-tts:v1.0"));
                    assert_eq!(output.voice.as_deref(), Some("af_heart"));
                    assert_eq!(output.language.as_deref(), Some("en-us"));
                    assert!(output
                        .params
                        .as_ref()
                        .is_some_and(|params| params.fields.is_empty()));
                    assert!(!event.response_id.is_empty());
                    assert!(response_id.replace(event.response_id).is_none());
                }
                Server::AudioDelta(event) => {
                    assert_eq!(response_id.as_deref(), Some(event.response_id.as_str()));
                    assert_eq!(event.sample_rate, 16_000);
                    assert!(event.audio.len() >= 2 && event.audio.len() % 2 == 0);
                    continued_audio |= rejected == invalid_replacements.len()
                        && event.audio.iter().any(|&byte| byte != 0);
                    if !received_audio && event.audio.iter().any(|&byte| byte != 0) {
                        received_audio = true;
                        for (replacement, model, _) in invalid_replacements {
                            send(
                                sender,
                                Client::ResponseStart(wire::ConversationResponseStart {
                                    generation_id: replacement.into(),
                                    supersedes_generation_id: generation_id.clone(),
                                    output: Some(wire::ConversationResponseOutput {
                                        model: Some(model.into()),
                                        ..Default::default()
                                    }),
                                    ..Default::default()
                                }),
                            )
                            .await;
                        }
                    }
                }
                Server::ResponseDone(event) => {
                    assert_eq!(event.generation_id, generation_id);
                    assert_eq!(response_id.as_deref(), Some(event.response_id.as_str()));
                    assert!(received_audio, "completed reply contained no audible PCM");
                    assert_eq!(rejected, invalid_replacements.len());
                    assert!(
                        continued_audio,
                        "active reply did not produce audio after both rejections"
                    );
                    break;
                }
                Server::TranscriptDone(_) => panic!("duplicate final in mixed-load conversation"),
                Server::AudioClear(_) => {
                    panic!("reply was cleared after a single verified user turn")
                }
                Server::ResponseCancelled(event) => {
                    panic!("mixed-load reply cancelled: {}", event.reason)
                }
                Server::Error(error) => {
                    let &(generation, _, message) =
                        invalid_replacements.get(rejected).unwrap_or_else(|| {
                            panic!("unexpected conversation error: {}", error.message)
                        });
                    assert!(error.recoverable);
                    assert_eq!(error.code, "command_invalid");
                    assert_eq!(error.generation_id, generation);
                    assert_eq!(error.message, message);
                    rejected += 1;
                    if rejected == invalid_replacements.len() {
                        send(
                            sender,
                            Client::ResponseDelta(wire::ConversationResponseDelta {
                                generation_id: generation_id.clone(),
                                delta: " The original reply is still active.".into(),
                                ..Default::default()
                            }),
                        )
                        .await;
                        send(
                            sender,
                            Client::ResponseCommit(wire::ConversationResponseCommit {
                                generation_id: generation_id.clone(),
                            }),
                        )
                        .await;
                    }
                }
                _ => (),
            }
        }
    }
}

pub(crate) fn assert_complete_context(context: Option<prost_types::Struct>) {
    let context = context.expect("missing speech context");
    assert_eq!(
        context.fields["status"].kind,
        Some(prost_types::value::Kind::StringValue("complete".into()))
    );
    for field in ["emotions", "vocal", "sounds"] {
        assert!(matches!(
            context.fields[field].kind,
            Some(prost_types::value::Kind::ListValue(_))
        ));
    }
}

async fn send(sender: &tokio::sync::mpsc::Sender<wire::ConverseClientMessage>, msg: Client) {
    sender
        .send(wire::ConverseClientMessage { msg: Some(msg) })
        .await
        .unwrap();
}
