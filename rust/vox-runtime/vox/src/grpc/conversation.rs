//! The gRPC `ConversationService`: one bidirectional stream per live
//! conversation, opened by a `session_update`.

use std::{sync::Arc, time::Duration};

use tokio::{
    sync::{mpsc, Semaphore},
    time::timeout,
};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status, Streaming};
use vox_stt::SmartTurn;

use super::{
    authenticate,
    wire::{
        conversation_service_server::{ConversationService, ConversationServiceServer},
        converse_client_message::Msg as Command,
        ConverseClientMessage, ConverseServerMessage,
    },
};
use crate::{conversation, Vox};

const CLIENT_IO_TIMEOUT: Duration = Duration::from_secs(2);
const SESSION_UPDATE_TIMEOUT: Duration = Duration::from_secs(5);
const CONCURRENT_CALLS: usize = 16;

/// The conversation service, requiring `key` when set and running at most
/// sixteen conversations at once.
pub(super) fn service(
    vox: Arc<Vox>,
    smart_turn: SmartTurn,
    key: Option<String>,
) -> ConversationServiceServer<Service> {
    ConversationServiceServer::new(Service {
        vox,
        smart_turn,
        key,
        calls: Arc::new(Semaphore::new(CONCURRENT_CALLS)),
    })
}

/// Runs each `Converse` call as a conversation over the shared engine.
pub(super) struct Service {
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
        let update = match timeout(SESSION_UPDATE_TIMEOUT, input.message()).await {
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
