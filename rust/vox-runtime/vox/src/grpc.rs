mod audio;
mod models;
mod realtime;

use std::{net::SocketAddr, sync::Arc, time::Duration};

use tokio::{
    net::TcpListener,
    sync::{mpsc, Semaphore},
    time::timeout,
};
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tonic::{transport::Server, Request, Response, Status, Streaming};
use vox_stt::SmartTurn;

use crate::{auth, conversation, Vox};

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
    smart_turn: SmartTurn,
    listen: SocketAddr,
    key: Option<String>,
) -> Result<(), tonic::transport::Error> {
    services(vox, smart_turn, key).serve(listen).await
}

pub async fn serve_listener(
    vox: Arc<Vox>,
    smart_turn: SmartTurn,
    listener: TcpListener,
    key: Option<String>,
) -> Result<(), tonic::transport::Error> {
    services(vox, smart_turn, key)
        .serve_with_incoming(TcpListenerStream::new(listener))
        .await
}

pub async fn serve_with_rtc(
    vox: Arc<Vox>,
    smart_turn: SmartTurn,
    rtc: Arc<crate::rtc::Rtc>,
    listener: TcpListener,
    key: Option<String>,
) -> Result<(), tonic::transport::Error> {
    services(vox, smart_turn, key.clone())
        .add_service(rtc.grpc(key))
        .serve_with_incoming(TcpListenerStream::new(listener))
        .await
}

fn services(
    vox: Arc<Vox>,
    smart_turn: SmartTurn,
    key: Option<String>,
) -> tonic::transport::server::Router {
    Server::builder()
        .add_service(service(vox.clone(), smart_turn, key.clone()))
        .add_service(audio::health_service(key.clone()))
        .add_service(models::service(vox.clone(), key.clone()))
        .add_service(audio::synthesis_service(vox.clone(), key.clone()))
        .add_service(realtime::service(vox.clone(), key.clone()))
        .add_service(audio::transcription_service(vox, key))
}

fn service(
    vox: Arc<Vox>,
    smart_turn: SmartTurn,
    key: Option<String>,
) -> ConversationServiceServer<Service> {
    ConversationServiceServer::new(Service {
        vox,
        smart_turn,
        key,
        calls: Arc::new(Semaphore::new(16)),
    })
}

struct Service {
    vox: Arc<Vox>,
    smart_turn: SmartTurn,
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
        let smart_turn = self.smart_turn.clone();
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
            let call =
                conversation::run(vox, smart_turn, update, command_input, event_output, None);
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

pub(crate) fn authenticate(
    metadata: &tonic::metadata::MetadataMap,
    configured: Option<&str>,
) -> Result<(), Status> {
    let authorization = metadata
        .get("authorization")
        .and_then(|value| value.to_str().ok());
    let api_key = metadata
        .get("x-api-key")
        .and_then(|value| value.to_str().ok());
    if auth::allowed(configured, authorization, api_key) {
        return Ok(());
    }
    Err(Status::unauthenticated("missing or invalid API key"))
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
