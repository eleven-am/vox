//! Unsupported model names are rejected the same way over gRPC and HTTP.

use crate::isis;
use tokio::process::Command;
use tokio::sync::mpsc;
use vox::grpc::wire;
use vox::grpc::wire::conversation_service_client::ConversationServiceClient;
use vox::grpc::wire::converse_client_message::Msg as Client;

pub(crate) async fn verify_conversation_model_errors(address: &str) {
    let mut client = ConversationServiceClient::connect(address.to_owned())
        .await
        .unwrap();
    for (stt, tts, expected) in [
        ("parakeet:unknown", "kokoro", tonic::Code::NotFound),
        ("kokoro", "kokoro", tonic::Code::InvalidArgument),
        ("parakeet", "chatterbox", tonic::Code::NotFound),
        ("parakeet", "parakeet", tonic::Code::InvalidArgument),
    ] {
        let frame = wire::ConverseClientMessage {
            msg: Some(Client::SessionUpdate(wire::ConversationSessionUpdate {
                stt_model: stt.into(),
                tts_model: tts.into(),
                ..Default::default()
            })),
        };
        let result = client
            .converse(isis::grpc_request(
                "/vox.ConversationService/Converse",
                tokio_stream::iter([frame]),
            ))
            .await;
        let error = match result {
            Ok(response) => response.into_inner().message().await.unwrap_err(),
            Err(error) => error,
        };
        assert_eq!(error.code(), expected, "{stt}, {tts}: {error}");
    }

    use wire::rtc_control_client_message::Msg as RtcInput;
    use wire::rtc_control_server_message::Msg as RtcOutput;
    let mut rtc = wire::rtc_service_client::RtcServiceClient::connect(address.to_owned())
        .await
        .unwrap();
    let session = rtc
        .create_session(isis::grpc_request(
            "/vox.RtcService/CreateSession",
            wire::RtcCreateSessionRequest::default(),
        ))
        .await
        .unwrap()
        .into_inner();
    let (sender, receiver) = mpsc::channel(2);
    for msg in [
        RtcInput::Attach(wire::RtcControlAttach {
            session_id: session.session_id,
        }),
        RtcInput::SessionUpdate(wire::ConversationSessionUpdate {
            tts_model: "chatterbox".into(),
            ..Default::default()
        }),
    ] {
        sender
            .send(wire::RtcControlClientMessage { msg: Some(msg) })
            .await
            .unwrap();
    }
    let mut events = rtc
        .control(isis::grpc_request(
            "/vox.RtcService/Control",
            tokio_stream::wrappers::ReceiverStream::new(receiver),
        ))
        .await
        .unwrap()
        .into_inner();
    assert!(matches!(
        events.message().await.unwrap().unwrap().msg,
        Some(RtcOutput::Attached(_))
    ));
    assert!(matches!(events.message().await.unwrap().unwrap().msg,
        Some(RtcOutput::Conversation(wire::ConverseServerMessage {
            msg: Some(wire::converse_server_message::Msg::Error(error)),
        })) if error.recoverable && error.code == "command_invalid" && error.message == "Model is not installed"));
    sender
        .send(wire::RtcControlClientMessage {
            msg: Some(RtcInput::SessionUpdate(
                wire::ConversationSessionUpdate::default(),
            )),
        })
        .await
        .unwrap();
    assert!(matches!(
        events.message().await.unwrap().unwrap().msg,
        Some(RtcOutput::Conversation(wire::ConverseServerMessage {
            msg: Some(wire::converse_server_message::Msg::SessionCreated(_)),
        }))
    ));
}

pub(crate) async fn verify_http_model_errors(address: &str, fixture: &std::path::Path) {
    let script = r#"
import json
import subprocess
import sys

address, keys, fixture = sys.argv[1:]
assertions = iter(json.loads(keys))

def assert_error(path, expected, *args):
    result = subprocess.check_output([
        'curl', '-sS', '--max-time', '10', '-H', f'x-isis-assertion: {next(assertions)}',
        '-w', '\n%{http_code}', *args, f'{address}/v1/audio/{path}',
    ])
    body, status = result.rsplit(b'\n', 1)
    assert int(status) == expected, (path, status, body)
    assert isinstance(json.loads(body)['detail'], str), body

for model, status in (('parakeet-stt:unknown', 404), ('kokoro', 400)):
    assert_error('transcriptions', status, '-F', f'file=@{fixture}', '-F', f'model={model}')
for model, status in (('kokoro:v2', 404), ('chatterbox', 404), ('parakeet', 400)):
    assert_error('speech', status, '-H', 'Content-Type: application/json',
                 '-d', json.dumps({'input': 'Hello.', 'model': model}))
    assert_error('voices', status, '--get', '--data-urlencode', f'model={model}')
"#;
    let result = Command::new("python3")
        .args([
            "-B",
            "-c",
            script,
            address,
            &isis::assertions(
                [("POST", "/v1/audio/transcriptions"); 2]
                    .into_iter()
                    .chain([("POST", "/v1/audio/speech"), ("GET", "/v1/audio/voices")].repeat(3)),
            ),
            fixture.to_str().unwrap(),
        ])
        .kill_on_drop(true)
        .output()
        .await
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}
