//! gRPC server reflection for the Vox services.

use prost::Message;
use prost_types::FileDescriptorSet;
use tonic_reflection::{
    pb::v1alpha::server_reflection_server::{ServerReflection, ServerReflectionServer},
    server::Builder,
};

pub(crate) const DESCRIPTORS: &[u8] = tonic::include_file_descriptor_set!("vox_descriptor");

/// The gRPC reflection service for Vox's protobuf descriptors; when RTC is
/// disabled, `RtcService` is left out of the advertised services.
pub(super) fn service(rtc_enabled: bool) -> ServerReflectionServer<impl ServerReflection> {
    let builder = Builder::configure();
    let builder = if rtc_enabled {
        builder.register_encoded_file_descriptor_set(DESCRIPTORS)
    } else {
        let mut descriptors = FileDescriptorSet::decode(DESCRIPTORS)
            .expect("generated Vox protobuf descriptors must decode");
        for file in &mut descriptors.file {
            if file.package() == "vox" {
                file.service
                    .retain(|service| service.name() != "RtcService");
            }
        }
        builder.register_file_descriptor_set(descriptors)
    };
    builder
        .build_v1alpha()
        .expect("generated Vox protobuf descriptors must support reflection")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::{net::TcpListener, time::timeout};
    use tokio_stream::wrappers::TcpListenerStream;
    use tonic::transport::{Channel, Server};
    use tonic_reflection::pb::v1alpha::{
        server_reflection_client::ServerReflectionClient,
        server_reflection_request::MessageRequest, server_reflection_response::MessageResponse,
        ServerReflectionRequest,
    };

    #[tokio::test]
    async fn reflection_describes_only_enabled_services_and_their_imports() {
        timeout(std::time::Duration::from_secs(5), async {
            for rtc_enabled in [false, true] {
                verify_services(rtc_enabled).await;
            }
        })
        .await
        .unwrap();
    }

    async fn verify_services(rtc_enabled: bool) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(
            Server::builder()
                .add_service(service(rtc_enabled))
                .serve_with_incoming(TcpListenerStream::new(listener)),
        );
        let channel = Channel::from_shared(address)
            .unwrap()
            .connect()
            .await
            .unwrap();
        let mut client = ServerReflectionClient::new(channel);
        let requests = [
            MessageRequest::ListServices(String::new()),
            MessageRequest::FileContainingSymbol("vox.TranscriptionService.Transcribe".into()),
            MessageRequest::FileByFilename("google/protobuf/struct.proto".into()),
            MessageRequest::FileContainingSymbol("vox.RtcService".into()),
        ]
        .map(|message_request| ServerReflectionRequest {
            message_request: Some(message_request),
            ..Default::default()
        });
        let mut replies = client
            .server_reflection_info(tokio_stream::iter(requests))
            .await
            .unwrap()
            .into_inner();
        let Some(MessageResponse::ListServicesResponse(list)) =
            replies.message().await.unwrap().unwrap().message_response
        else {
            panic!("reflection did not list services");
        };
        let mut expected = vec![
            "grpc.reflection.v1alpha.ServerReflection",
            "vox.ConversationService",
            "vox.HealthService",
            "vox.ModelService",
            "vox.StreamingService",
            "vox.SynthesisService",
            "vox.TranscriptionService",
        ];
        if rtc_enabled {
            expected.push("vox.RtcService");
        }
        let mut names: Vec<_> = list.service.iter().map(|name| name.name.as_str()).collect();
        names.sort_unstable();
        expected.sort_unstable();
        assert_eq!(names, expected);

        let Some(MessageResponse::FileDescriptorResponse(files)) =
            replies.message().await.unwrap().unwrap().message_response
        else {
            panic!("reflection did not resolve the transcription method");
        };
        let vox =
            prost_types::FileDescriptorProto::decode(files.file_descriptor_proto[0].as_slice())
                .unwrap();
        assert_eq!(vox.name(), "vox.proto");
        assert!(vox
            .dependency
            .iter()
            .any(|name| name == "google/protobuf/struct.proto"));
        assert_eq!(
            vox.service.iter().any(|entry| entry.name() == "RtcService"),
            rtc_enabled
        );

        let Some(MessageResponse::FileDescriptorResponse(files)) =
            replies.message().await.unwrap().unwrap().message_response
        else {
            panic!("reflection did not resolve imported struct.proto");
        };
        let dependency =
            prost_types::FileDescriptorProto::decode(files.file_descriptor_proto[0].as_slice())
                .unwrap();
        assert_eq!(dependency.name(), "google/protobuf/struct.proto");

        if rtc_enabled {
            assert!(matches!(
                replies.message().await.unwrap().unwrap().message_response,
                Some(MessageResponse::FileDescriptorResponse(_))
            ));
            assert!(replies.message().await.unwrap().is_none());
        } else {
            assert_eq!(
                replies.message().await.unwrap_err().code(),
                tonic::Code::NotFound
            );
        }
        server.abort();
    }
}
