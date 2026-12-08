use std::{net::SocketAddr, sync::Arc, time::Duration};

use subtle::ConstantTimeEq;
use tokio::{
    net::TcpListener,
    sync::{mpsc, Semaphore},
    time::timeout,
};
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tonic::{transport::Server, Request, Response, Status, Streaming};
use vox_stt::EndpointModels;

use crate::{conversation, Vox};

pub mod wire {
    tonic::include_proto!("vox");
}

use wire::{
    conversation_service_server::{ConversationService, ConversationServiceServer},
    converse_client_message::Msg as Command,
    ConverseClientMessage, ConverseServerMessage,
};

const CLIENT_IO_TIMEOUT: Duration = Duration::from_secs(2);

pub async fn serve(
    vox: Arc<Vox>,
    endpoint_models: EndpointModels,
    listen: SocketAddr,
    key: Option<String>,
) -> Result<(), tonic::transport::Error> {
    Server::builder()
        .add_service(service(vox, endpoint_models, key))
        .serve(listen)
        .await
}

pub async fn serve_listener(
    vox: Arc<Vox>,
    endpoint_models: EndpointModels,
    listener: TcpListener,
    key: Option<String>,
) -> Result<(), tonic::transport::Error> {
    Server::builder()
        .add_service(service(vox, endpoint_models, key))
        .serve_with_incoming(TcpListenerStream::new(listener))
        .await
}

fn service(
    vox: Arc<Vox>,
    endpoint_models: EndpointModels,
    key: Option<String>,
) -> ConversationServiceServer<Service> {
    ConversationServiceServer::new(Service {
        vox,
        endpoint_models,
        key,
        calls: Arc::new(Semaphore::new(16)),
    })
}

struct Service {
    vox: Arc<Vox>,
    endpoint_models: EndpointModels,
    key: Option<String>,
    calls: Arc<Semaphore>,
}

#[tonic::async_trait]
impl ConversationService for Service {
    type ConverseStream = ReceiverStream<Result<ConverseServerMessage, Status>>;

    async fn converse(
        &self,
        request: Request<Streaming<ConverseClientMessage>>,
    ) -> Result<Response<Self::ConverseStream>, Status> {
        authenticate(request.metadata(), self.key.as_deref())?;
        let permit = self
            .calls
            .clone()
            .try_acquire_owned()
            .map_err(|_| Status::resource_exhausted("conversation call limit reached"))?;
        let mut input = request.into_inner();
        let update = match timeout(Duration::from_secs(5), input.message()).await {
            Ok(Ok(Some(message))) => match message.msg {
                Some(Command::SessionUpdate(update)) => update,
                _ => return Err(Status::invalid_argument("send session_update first")),
            },
            Ok(Err(status)) => return Err(status),
            Ok(Ok(None)) => return Err(Status::invalid_argument("missing session_update")),
            Err(_) => return Err(Status::deadline_exceeded("session_update was not received")),
        };
        let (output, events) = mpsc::channel(2);
        let (commands, command_input) = mpsc::channel(1);
        let (event_output, mut replies) = mpsc::channel(1);
        let vox = self.vox.clone();
        let endpoint_models = self.endpoint_models.clone();
        tokio::spawn(async move {
            let _permit = permit;
            let read = async move {
                while let Some(message) = input.message().await? {
                    if commands.send(message.msg).await.is_err() {
                        break;
                    }
                }
                Ok::<_, Status>(())
            };
            let call = conversation::run(vox, endpoint_models, update, command_input, event_output);
            let handle = async {
                let drive = async {
                    tokio::pin!(read);
                    tokio::pin!(call);
                    tokio::select! {
                        result = &mut call => result,
                        result = &mut read => { result?; call.await }
                    }
                };
                let deliver = async {
                    while let Some(event) = replies.recv().await {
                        timeout(
                            CLIENT_IO_TIMEOUT,
                            output.send(Ok(ConverseServerMessage { msg: Some(event) })),
                        )
                        .await
                        .map_err(|_| Status::resource_exhausted("gRPC output stalled"))?
                        .map_err(|_| Status::cancelled("gRPC client disconnected"))?;
                    }
                    Ok::<_, Status>(())
                };
                tokio::try_join!(drive, deliver).map(|_| ())
            };
            let result = tokio::select! {
                biased;
                _ = output.closed() => return,
                result = handle => result,
            };
            if let Err(status) = result {
                let _ = timeout(CLIENT_IO_TIMEOUT, output.send(Err(status))).await;
            }
        });
        Ok(Response::new(ReceiverStream::new(events)))
    }
}

fn authenticate(
    metadata: &tonic::metadata::MetadataMap,
    configured: Option<&str>,
) -> Result<(), Status> {
    let Some(key) = configured else {
        return Ok(());
    };
    let supplied = metadata
        .get("authorization")
        .and_then(|value| value.to_str().ok())
        .and_then(bearer_token)
        .or_else(|| {
            metadata
                .get("x-api-key")
                .and_then(|value| value.to_str().ok())
                .and_then(nonempty)
        });
    if supplied.is_some_and(|value| bool::from(value.as_bytes().ct_eq(key.as_bytes()))) {
        return Ok(());
    }
    Err(Status::unauthenticated("missing or invalid API key"))
}

fn bearer_token(raw: &str) -> Option<&str> {
    let raw = raw.trim();
    let prefix = raw.get(..7)?;
    if !prefix.eq_ignore_ascii_case("bearer ") {
        return None;
    }
    nonempty(&raw[7..])
}

fn nonempty(value: &str) -> Option<&str> {
    let trim = value.trim();
    (!trim.is_empty()).then_some(trim)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tonic::metadata::MetadataMap;

    #[test]
    fn bearer_has_precedence_and_matches_existing_normalization() {
        let mut metadata = MetadataMap::new();
        metadata.insert("x-api-key", "valid".parse().unwrap());
        metadata.insert("authorization", "Bearer invalid".parse().unwrap());
        assert!(authenticate(&metadata, Some("valid")).is_err());
        metadata.insert("authorization", "bEaReR  valid".parse().unwrap());
        assert!(authenticate(&metadata, Some("valid")).is_ok());
        metadata.insert("authorization", "Basic irrelevant".parse().unwrap());
        assert!(authenticate(&metadata, Some("valid")).is_ok());
    }
}
