//! Service discovery over gRPC reflection and HTTP.

use crate::client_processes::curl;
use crate::isis;
use tokio::process::Command;
use tonic_reflection::pb::v1alpha::server_reflection_client::ServerReflectionClient;
use tonic_reflection::pb::v1alpha::server_reflection_request::MessageRequest;
use tonic_reflection::pb::v1alpha::server_reflection_response::MessageResponse;
use tonic_reflection::pb::v1alpha::ServerReflectionRequest;
use vox::grpc::wire;

pub(crate) async fn verify_grpc_discovery(address: &str) {
    let channel = tonic::transport::Channel::from_shared(address.to_owned())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut discovery = ServerReflectionClient::new(channel);
    let request = ServerReflectionRequest {
        message_request: Some(MessageRequest::ListServices(String::new())),
        ..Default::default()
    };
    let mut stream = discovery
        .server_reflection_info(isis::grpc_request(
            "/grpc.reflection.v1alpha.ServerReflection/ServerReflectionInfo",
            tokio_stream::iter([request]),
        ))
        .await
        .unwrap()
        .into_inner();
    let Some(MessageResponse::ListServicesResponse(list)) =
        stream.message().await.unwrap().unwrap().message_response
    else {
        panic!("no service list from the authenticated Vox server");
    };
    assert!(list
        .service
        .iter()
        .any(|entry| entry.name == "vox.RtcService"));

    let mut rtc = wire::rtc_service_client::RtcServiceClient::connect(address.to_owned())
        .await
        .unwrap();
    let request = wire::RtcCreateSessionRequest::default();
    assert_eq!(
        rtc.create_session(request).await.unwrap_err().code(),
        tonic::Code::Unauthenticated
    );
    let rtc_session = rtc
        .create_session(isis::grpc_request("/vox.RtcService/CreateSession", request))
        .await
        .unwrap()
        .into_inner();
    assert!(!rtc_session.session_id.is_empty());
}

pub(crate) async fn verify_http_discovery(address: &str) {
    let url = format!("{address}/openapi.json");
    let denied = Command::new("curl")
        .args([
            "-sS",
            "--max-time",
            "10",
            "-w",
            "%{http_code}",
            "-o",
            "/dev/null",
            &url,
        ])
        .output()
        .await
        .unwrap();
    assert!(denied.status.success());
    assert_eq!(denied.stdout, b"401");
    let credential = isis::header("GET", &url);
    let document: serde_json::Value =
        serde_json::from_slice(&curl(["-H", &credential, &url]).await).unwrap();
    assert_eq!(document["openapi"], "3.1.0");
    assert!(document["paths"]["/v1/rtc/sessions"]["post"].is_object());
    assert!(document["paths"]["/v1/socket/tickets"]["post"].is_object());
}
