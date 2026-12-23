mod audio;
mod closing;
mod models;
mod output;
mod realtime;
mod reflection;

use std::{net::SocketAddr, sync::Arc, time::Duration};

use tokio::{
    net::TcpListener,
    sync::{mpsc, Semaphore},
    time::timeout,
};
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tonic::{transport::server::Router, transport::Server, Request, Response, Status, Streaming};
use tower::layer::util::{Identity, Stack};
use vox_stt::SmartTurn;

use crate::{auth, conversation, models::SelectionError, shutdown::ShutdownSignal, Vox};

pub mod wire {
    tonic::include_proto!("vox");
}

use wire::{
    conversation_service_server::{ConversationService, ConversationServiceServer},
    converse_client_message::Msg as Command,
    ConverseClientMessage, ConverseServerMessage,
};

pub(crate) use output::json_struct;

const CLIENT_IO_TIMEOUT: Duration = Duration::from_secs(2);

pub(crate) fn model_selection_status(error: SelectionError) -> Status {
    match error {
        SelectionError::Missing => Status::not_found(error.message()),
        SelectionError::WrongKind(_) => Status::invalid_argument(error.message()),
    }
}

impl From<conversation::Error> for Status {
    fn from(error: conversation::Error) -> Self {
        let message = error.message();
        match error {
            conversation::Error::Invalid(_) => Status::invalid_argument(message),
            conversation::Error::NotFound(_) => Status::not_found(message),
            conversation::Error::Conflict(_) => Status::failed_precondition(message),
            conversation::Error::Busy(_) => Status::resource_exhausted(message),
            conversation::Error::Deadline(_) => Status::deadline_exceeded(message),
            conversation::Error::Closed(_) => Status::cancelled(message),
            conversation::Error::Unavailable(_) => Status::unavailable(message),
            conversation::Error::Internal(_) => Status::internal(message),
        }
    }
}

pub(crate) fn struct_json(value: prost_types::Struct) -> serde_json::Value {
    serde_json::Value::Object(struct_json_map(value))
}

/// Converts a protobuf `Struct` into the equivalent JSON object.
pub(crate) fn struct_json_map(
    value: prost_types::Struct,
) -> serde_json::Map<String, serde_json::Value> {
    value
        .fields
        .into_iter()
        .map(|(key, value)| (key, value_json(value)))
        .collect()
}

fn value_json(value: prost_types::Value) -> serde_json::Value {
    use prost_types::value::Kind;
    match value.kind {
        Some(Kind::StringValue(value)) => serde_json::Value::String(value),
        Some(Kind::NumberValue(value))
            if value.fract() == 0.0 && value >= 0.0 && value <= u32::MAX as f64 =>
        {
            serde_json::Value::Number((value as u32).into())
        }
        Some(Kind::NumberValue(value)) => serde_json::json!(value),
        Some(Kind::BoolValue(value)) => serde_json::Value::Bool(value),
        Some(Kind::StructValue(value)) => struct_json(value),
        Some(Kind::ListValue(value)) => {
            serde_json::Value::Array(value.values.into_iter().map(value_json).collect())
        }
        _ => serde_json::Value::Null,
    }
}

pub async fn serve(
    vox: Arc<Vox>,
    smart_turn: SmartTurn,
    listen: SocketAddr,
    key: Option<String>,
) -> Result<(), tonic::transport::Error> {
    services(
        vox,
        smart_turn,
        key,
        None,
        crate::http::DEFAULT_UPLOAD_BYTES,
        ShutdownSignal::never(),
    )
    .serve(listen)
    .await
}

pub async fn serve_listener(
    vox: Arc<Vox>,
    smart_turn: SmartTurn,
    listener: TcpListener,
    key: Option<String>,
) -> Result<(), tonic::transport::Error> {
    services(
        vox,
        smart_turn,
        key,
        None,
        crate::http::DEFAULT_UPLOAD_BYTES,
        ShutdownSignal::never(),
    )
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
    serve_with_rtc_upload_limit(
        vox,
        smart_turn,
        rtc,
        listener,
        key,
        crate::http::DEFAULT_UPLOAD_BYTES,
        ShutdownSignal::never(),
    )
    .await
}

/// Serves every gRPC service, including RTC, on `listener` with the given
/// upload limit. Once `shutdown` fires the server stops accepting
/// connections, response streams still open after the stream grace period
/// end with `UNAVAILABLE`, and the call returns when the connections close.
pub async fn serve_with_rtc_upload_limit(
    vox: Arc<Vox>,
    smart_turn: SmartTurn,
    rtc: Arc<crate::rtc::Rtc>,
    listener: TcpListener,
    key: Option<String>,
    upload_bytes: usize,
    shutdown: ShutdownSignal,
) -> Result<(), tonic::transport::Error> {
    services(
        vox,
        smart_turn,
        key,
        Some(rtc),
        upload_bytes,
        shutdown.clone(),
    )
    .serve_with_incoming_shutdown(TcpListenerStream::new(listener), shutdown.requested())
    .await
}

fn services(
    vox: Arc<Vox>,
    smart_turn: SmartTurn,
    key: Option<String>,
    rtc: Option<Arc<crate::rtc::Rtc>>,
    upload_bytes: usize,
    shutdown: ShutdownSignal,
) -> Router<
    Stack<
        tower::util::MapResponseLayer<
            impl FnOnce(
                    axum::http::Response<tonic::body::Body>,
                ) -> axum::http::Response<tonic::body::Body>
                + Clone
                + Send
                + Sync
                + 'static,
        >,
        Identity,
    >,
> {
    let rtc = rtc.map(|rtc| rtc.grpc(key.clone()));
    Server::builder()
        .layer(closing::close_streams(shutdown))
        .add_service(reflection::service(rtc.is_some()))
        .add_service(service(vox.clone(), smart_turn, key.clone()))
        .add_service(audio::health_service(vox.clone(), key.clone()))
        .add_service(models::service(vox.clone(), key.clone()))
        .add_service(audio::synthesis_service(vox.clone(), key.clone()))
        .add_service(realtime::service(vox.clone(), key.clone()))
        .add_service(audio::transcription_service(vox, key, upload_bytes))
        .add_optional_service(rtc)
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
            let call = async {
                conversation::run(vox, smart_turn, update, command_input, event_output, None)
                    .await
                    .map_err(Status::from)
            };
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
