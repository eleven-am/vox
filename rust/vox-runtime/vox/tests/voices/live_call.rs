//! A live conversation call that renders speech with a chosen voice.

use crate::{KEY, WAV_TEXT};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio::time::timeout;
use tokio_stream::wrappers::ReceiverStream;
use vox::grpc::wire;
use vox::grpc::wire::conversation_service_client::ConversationServiceClient;
use vox::grpc::wire::converse_client_message::Msg as Client;
use vox::grpc::wire::converse_server_message::Msg as Server;
use vox_tts::CHATTERBOX_MODEL;

pub(crate) struct LiveCall {
    pub(crate) commands: mpsc::Sender<wire::ConverseClientMessage>,
    pub(crate) replies: tonic::Streaming<wire::ConverseServerMessage>,
}

impl LiveCall {
    pub(crate) async fn open(address: String, voice: &str) -> Self {
        let mut client = ConversationServiceClient::connect(address).await.unwrap();
        let (commands, rx) = mpsc::channel(4);
        commands
            .send(wire::ConverseClientMessage {
                msg: Some(Client::SessionUpdate(wire::ConversationSessionUpdate {
                    tts_model: CHATTERBOX_MODEL.into(),
                    voice: voice.into(),
                    sample_rate: 24_000,
                    ..Default::default()
                })),
            })
            .await
            .unwrap();
        let mut request = tonic::Request::new(ReceiverStream::new(rx));
        request.metadata_mut().insert(
            "x-api-key",
            KEY.split_whitespace().last().unwrap().parse().unwrap(),
        );
        let replies = client.converse(request).await.unwrap().into_inner();
        let mut call = Self { commands, replies };
        assert!(matches!(call.next().await, Server::SessionCreated(_)));
        call
    }

    pub(crate) async fn render(
        &mut self,
        generation: &str,
        voice: Option<String>,
    ) -> Result<Vec<u8>, String> {
        self.send(Client::ResponseStart(wire::ConversationResponseStart {
            generation_id: generation.into(),
            output: voice.map(|voice| wire::ConversationResponseOutput {
                voice: Some(voice),
                ..Default::default()
            }),
            ..Default::default()
        }))
        .await;
        let expected = generation.to_owned();
        let created = loop {
            match self.next().await {
                Server::ResponseCreated(event) if event.generation_id == expected => {
                    break event.response_id
                }
                Server::Error(event) => return Err(event.code),
                _ => (),
            }
        };
        self.send(Client::ResponseDelta(wire::ConversationResponseDelta {
            generation_id: generation.into(),
            delta: WAV_TEXT.into(),
            ..Default::default()
        }))
        .await;
        self.send(Client::ResponseCommit(wire::ConversationResponseCommit {
            generation_id: generation.into(),
        }))
        .await;
        let mut audio = Vec::new();
        loop {
            match self.next().await {
                Server::AudioDelta(event) if event.response_id == created => {
                    audio.extend(event.audio)
                }
                Server::ResponseDone(event) if event.response_id == created => return Ok(audio),
                Server::Error(event) => return Err(event.code),
                _ => (),
            }
        }
    }

    pub(crate) async fn next(&mut self) -> Server {
        timeout(Duration::from_secs(60), self.replies.message())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
            .msg
            .unwrap()
    }

    pub(crate) async fn send(&self, msg: Client) {
        self.commands
            .send(wire::ConverseClientMessage { msg: Some(msg) })
            .await
            .unwrap();
    }
}
