//! Voice deletion over gRPC requires configuration, authentication and a valid id.

use crate::server::ServerInstance;
use crate::KEY;
use std::path::Path;
use tokio::net::TcpListener;
use vox::grpc::wire;
use vox::grpc::wire::synthesis_service_client::SynthesisServiceClient;

pub(crate) async fn verify_grpc_voice_deletion(server: &ServerInstance, assets: &Path, id: &str) {
    let grpc = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", grpc.local_addr().unwrap());
    let turn = vox_stt::SmartTurn::load(&assets.join("smart-turn.onnx")).unwrap();
    let keyless = tokio::spawn(vox::grpc::serve_listener(
        server.vox.clone(),
        turn,
        grpc,
        None,
    ));
    let mut unconfigured = SynthesisServiceClient::connect(address).await.unwrap();
    let request = wire::DeleteVoiceRequest { id: id.into() };
    let rejected = unconfigured.delete_voice(request.clone()).await;
    keyless.abort();
    let _ = keyless.await;
    assert_eq!(rejected.unwrap_err().code(), tonic::Code::Unavailable);

    let mut keyed = SynthesisServiceClient::connect(server.grpc.clone())
        .await
        .unwrap();
    assert_eq!(
        keyed
            .delete_voice(request.clone())
            .await
            .unwrap_err()
            .code(),
        tonic::Code::Unauthenticated
    );
    let with_key = |request| {
        let mut request = tonic::Request::new(request);
        request.metadata_mut().insert(
            "authorization",
            KEY.split_once(": ").unwrap().1.parse().unwrap(),
        );
        request
    };
    assert_eq!(
        keyed
            .delete_voice(with_key(wire::DeleteVoiceRequest::default()))
            .await
            .unwrap_err()
            .code(),
        tonic::Code::InvalidArgument
    );
    let deleted = keyed
        .delete_voice(with_key(request.clone()))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(deleted.id, id);
    assert!(deleted.deleted);
    assert_eq!(
        keyed
            .delete_voice(with_key(request))
            .await
            .unwrap_err()
            .code(),
        tonic::Code::NotFound
    );
}
