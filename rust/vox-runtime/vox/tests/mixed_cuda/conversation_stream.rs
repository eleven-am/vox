//! Sending commands to, and reading replies from, a live gRPC conversation stream.

use tokio::sync::mpsc;
use vox::grpc::wire;
use vox::grpc::wire::converse_client_message::Msg as Command;
use vox::grpc::wire::converse_server_message::Msg as Reply;

pub(crate) async fn send_command(
    commands: &mpsc::Sender<wire::ConverseClientMessage>,
    command: Command,
) {
    commands
        .send(wire::ConverseClientMessage { msg: Some(command) })
        .await
        .unwrap();
}

pub(crate) async fn next_reply(
    stream: &mut tonic::Streaming<wire::ConverseServerMessage>,
) -> Reply {
    let reply = next_wire_reply(stream).await;
    if let Reply::Error(error) = &reply {
        panic!("{}: {}", error.code, error.message);
    }
    reply
}

pub(crate) async fn next_wire_reply(
    stream: &mut tonic::Streaming<wire::ConverseServerMessage>,
) -> Reply {
    stream.message().await.unwrap().unwrap().msg.unwrap()
}

pub(crate) async fn start_reply(
    commands: &mpsc::Sender<wire::ConverseClientMessage>,
    generation: &str,
    text: String,
) {
    let generation_id = generation.to_owned();
    send_command(
        commands,
        Command::ResponseStart(wire::ConversationResponseStart {
            generation_id: generation_id.clone(),
            ..Default::default()
        }),
    )
    .await;
    send_command(
        commands,
        Command::ResponseDelta(wire::ConversationResponseDelta {
            generation_id: generation_id.clone(),
            delta: text,
            ..Default::default()
        }),
    )
    .await;
    send_command(
        commands,
        Command::ResponseCommit(wire::ConversationResponseCommit { generation_id }),
    )
    .await;
}
