//! Opening and closing a conversation call, feeding it audio in real time, and capturing reply audio.

use crate::conversation_stream::{next_reply, send_command};
use crate::live_grpc::audio_clock::{audio_time, FRAME};
use std::time::Duration;
use tokio::sync::mpsc::Sender;
use tokio::time::{sleep_until, timeout, Instant};
use tokio_stream::wrappers::ReceiverStream;
use tonic::transport::Channel;
use tonic::Streaming;
use vox::grpc::wire;
use vox::grpc::wire::conversation_service_client::ConversationServiceClient;
use vox::grpc::wire::converse_client_message::Msg as Command;
use vox::grpc::wire::converse_server_message::Msg as Reply;
use vox::Vox;
use vox_stt::SAMPLE_RATE;

pub(crate) type Client = ConversationServiceClient<Channel>;
pub(crate) type Commands = Sender<wire::ConverseClientMessage>;
pub(crate) type Replies = Streaming<wire::ConverseServerMessage>;

pub(crate) async fn open(client: &mut Client) -> (Commands, Replies) {
    open_with_policy(client, None).await
}

pub(crate) async fn open_with_previews(client: &mut Client) -> (Commands, Replies) {
    open_with_preview_mode(client, true).await
}

pub(crate) async fn open_with_preview_mode(
    client: &mut Client,
    enabled: bool,
) -> (Commands, Replies) {
    open_conversation(
        client,
        wire::ConversationSessionUpdate {
            turn_previews: enabled,
            ..Default::default()
        },
    )
    .await
}

pub(crate) async fn open_with_policy(
    client: &mut Client,
    policy: Option<wire::ConversationTurnPolicy>,
) -> (Commands, Replies) {
    open_conversation(
        client,
        wire::ConversationSessionUpdate {
            policy,
            ..Default::default()
        },
    )
    .await
}

pub(crate) async fn open_conversation(
    client: &mut Client,
    update: wire::ConversationSessionUpdate,
) -> (Commands, Replies) {
    let (commands, requests) = tokio::sync::mpsc::channel(2);
    let turn_previews = update.turn_previews;
    send_command(&commands, Command::SessionUpdate(update)).await;
    let mut replies = client
        .converse(ReceiverStream::new(requests))
        .await
        .unwrap()
        .into_inner();
    let Reply::SessionCreated(session) = next_reply(&mut replies).await else {
        panic!("missing session creation");
    };
    assert_eq!(session.turn_previews, turn_previews);
    (commands, replies)
}

pub(crate) async fn disconnect(commands: Commands, replies: Replies, vox: &Vox) {
    drop(replies);
    drop(commands);
    timeout(Duration::from_secs(5), async {
        while vox.stt.load().live_sessions != 0 || vox.kokoro().load().replies != 0 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("gRPC call retained model admission");
}

pub(crate) async fn play(commands: &Commands, start: Instant, pcm: &[i16], tail: usize) {
    let silence = vec![0; tail];
    let mut sent = 0;
    for frame in pcm.chunks(FRAME).chain(silence.chunks(FRAME)) {
        sent += frame.len();
        sleep_until(start + audio_time(sent)).await;
        send_command(
            commands,
            Command::AudioAppend(wire::ConversationAudioAppend {
                pcm16: frame
                    .iter()
                    .flat_map(|sample| sample.to_le_bytes())
                    .collect(),
                sample_rate: SAMPLE_RATE,
            }),
        )
        .await;
    }
}

pub(crate) async fn capture_audio(replies: &mut Replies, at_least: usize) -> (String, Vec<i16>) {
    let mut pcm = Vec::new();
    let mut response = None;
    loop {
        if let Reply::AudioDelta(event) = next_reply(replies).await {
            assert_eq!(event.sample_rate, SAMPLE_RATE);
            assert_eq!(
                response.get_or_insert(event.response_id.clone()).as_str(),
                event.response_id
            );
            pcm.extend(
                event
                    .audio
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| i16::from_le_bytes(*pair)),
            );
            if pcm.len() >= at_least && pcm.iter().any(|sample| sample.unsigned_abs() >= 32) {
                return (response.unwrap(), pcm);
            }
        }
    }
}
