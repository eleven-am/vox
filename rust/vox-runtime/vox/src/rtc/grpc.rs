//! The gRPC `RtcService`: session bootstrap and the RTC control stream.

use std::{sync::Arc, time::Duration};

use tokio::{sync::mpsc, time::timeout};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status, Streaming};
use webrtc::peer_connection::RTCIceCandidateInit;

use super::{
    protocol::{self, ApplicationEvent},
    Call, Control, ControlCommand, ControlEvent, Rtc,
};
use crate::{
    conversation::Error,
    grpc::{
        authenticate,
        wire::{
            self, converse_client_message::Msg as Conversation,
            rtc_control_client_message::Msg as Input, rtc_control_server_message::Msg as Output,
            rtc_service_server::RtcService,
        },
    },
};

const IO_TIMEOUT: Duration = Duration::from_secs(2);

/// The gRPC `RtcService`: session bootstrap and the control stream.
pub(crate) struct Service {
    rtc: Arc<Rtc>,
    key: Option<String>,
}

impl Service {
    /// A service that requires `key`, when set, on every call.
    pub(super) fn new(rtc: Arc<Rtc>, key: Option<String>) -> Self {
        Self { rtc, key }
    }
}

#[tonic::async_trait]
impl RtcService for Service {
    type ControlStream = ReceiverStream<Result<wire::RtcControlServerMessage, Status>>;

    async fn create_session(
        &self,
        request: Request<wire::RtcCreateSessionRequest>,
    ) -> Result<Response<wire::RtcSessionBootstrap>, Status> {
        authenticate(request.metadata(), self.key.as_deref())?;
        self.rtc
            .registry
            .create(Control::Grpc, request.into_inner().browser_events)
            .map(Response::new)
            .map_err(Status::from)
    }

    async fn control(
        &self,
        request: Request<Streaming<wire::RtcControlClientMessage>>,
    ) -> Result<Response<Self::ControlStream>, Status> {
        authenticate(request.metadata(), self.key.as_deref())?;
        let mut input = request.into_inner();
        let first = timeout(Duration::from_secs(5), input.message())
            .await
            .map_err(|_| Status::deadline_exceeded("RTC attach was not received"))??;
        let Some(Input::Attach(attach)) = first.and_then(|message| message.msg) else {
            return Err(Status::invalid_argument("Send RTC attach first"));
        };
        let id = attach.session_id;
        let Call {
            commands,
            mut events,
        } = self.rtc.attach(&id, Control::Grpc)?;
        let (output, stream) = mpsc::channel(16);
        tokio::spawn(async move {
            let mut input_open = true;
            loop {
                tokio::select! {
                    _ = output.closed() => break,
                    next = input.message(), if input_open => match next {
                        Ok(Some(next)) => match to_command(next.msg) {
                            Ok(command) => {
                                if !matches!(timeout(IO_TIMEOUT, commands.send(command)).await, Ok(Ok(()))) {
                                    break;
                                }
                            }
                            Err(error) => {
                                if !deliver(&output, to_event(ControlEvent::error(error, true, None), &id)).await {
                                    break;
                                }
                            }
                        },
                        Ok(None) => {
                            input_open = false;
                            let _ = timeout(IO_TIMEOUT, commands.send(ControlCommand::Close("transport_closed".into()))).await;
                        }
                        Err(error) => {
                            let _ = timeout(IO_TIMEOUT, output.send(Err(error))).await;
                            break;
                        }
                    },
                    event = events.recv() => match event {
                        Some(event) => if !deliver(&output, to_event(event, &id)).await { break; },
                        None => break,
                    },
                }
            }
        });
        Ok(Response::new(ReceiverStream::new(stream)))
    }
}

async fn deliver(
    output: &mpsc::Sender<Result<wire::RtcControlServerMessage, Status>>,
    msg: Output,
) -> bool {
    matches!(
        timeout(
            IO_TIMEOUT,
            output.send(Ok(wire::RtcControlServerMessage { msg: Some(msg) }))
        )
        .await,
        Ok(Ok(()))
    )
}

fn to_command(input: Option<Input>) -> Result<ControlCommand, Error> {
    Ok(match input {
        Some(Input::SessionUpdate(update)) => {
            ControlCommand::Conversation(Conversation::SessionUpdate(update))
        }
        Some(Input::ResponseStart(command)) => {
            ControlCommand::Conversation(Conversation::ResponseStart(command))
        }
        Some(Input::ResponseDelta(command)) => {
            ControlCommand::Conversation(Conversation::ResponseDelta(command))
        }
        Some(Input::ResponseCommit(command)) => {
            ControlCommand::Conversation(Conversation::ResponseCommit(command))
        }
        Some(Input::ResponseCancel(command)) => {
            ControlCommand::Conversation(Conversation::ResponseCancel(command))
        }
        Some(Input::ResponseReplaceText(command)) => {
            ControlCommand::Conversation(Conversation::ResponseReplaceText(command))
        }
        Some(Input::Offer(offer)) => ControlCommand::Offer(offer),
        Some(Input::Candidate(candidate)) => ControlCommand::Candidate {
            generation: candidate.generation,
            candidate: Some(RTCIceCandidateInit {
                candidate: candidate.candidate,
                sdp_mid: candidate.sdp_mid,
                sdp_mline_index: candidate
                    .sdp_m_line_index
                    .map(u16::try_from)
                    .transpose()
                    .map_err(|_| Error::Invalid("Invalid RTC media line index".into()))?,
                username_fragment: candidate.username_fragment,
                ..Default::default()
            }),
        },
        Some(Input::CandidatesComplete(marker)) => ControlCommand::Candidate {
            candidate: None,
            generation: marker.generation,
        },
        Some(Input::Close(close)) => ControlCommand::Close(close.reason),
        Some(Input::ClientEvent(event)) => {
            let payload = if event.payload_json.is_empty() {
                serde_json::Value::Null
            } else {
                serde_json::from_str(&event.payload_json)
                    .map_err(|_| Error::Invalid("Invalid browser event JSON".into()))?
            };
            ControlCommand::ToBrowser(ApplicationEvent {
                event: event.event,
                payload,
            })
        }
        Some(Input::Attach(_)) | None => {
            return Err(Error::Invalid("Invalid RTC control command".into()))
        }
    })
}

fn to_event(event: ControlEvent, id: &str) -> Output {
    match event {
        ControlEvent::Attached => Output::Attached(wire::RtcSessionAttached {
            session_id: id.into(),
            provider: "grpc".into(),
        }),
        ControlEvent::Answer { answer, generation } => Output::Answer(wire::RtcControlAnswer {
            session_id: id.into(),
            answer: Some(answer),
            generation,
        }),
        ControlEvent::Candidate {
            candidate: None,
            generation,
        } => Output::CandidatesComplete(wire::RtcIceCandidatesComplete { generation }),
        ControlEvent::Candidate {
            candidate: Some(candidate),
            generation,
        } => Output::Candidate(wire::RtcIceCandidate {
            candidate: candidate.candidate,
            sdp_mid: candidate.sdp_mid,
            sdp_m_line_index: candidate.sdp_mline_index.map(u32::from),
            username_fragment: candidate.username_fragment,
            generation,
        }),
        ControlEvent::Error {
            code,
            message,
            recoverable,
            generation,
        } => Output::Error(wire::RtcSignalingError {
            code: code.into(),
            message,
            recoverable,
            generation,
            ..Default::default()
        }),
        ControlEvent::Closed(reason) => Output::Closed(wire::RtcControlClosed {
            session_id: id.into(),
            reason,
        }),
        ControlEvent::FromBrowser(event) => Output::BrowserEvent(wire::RtcClientEvent {
            event: event.event,
            payload_json: event.payload.to_string(),
        }),
        ControlEvent::Conversation(event) => {
            Output::Conversation(wire::ConverseServerMessage { msg: Some(event) })
        }
        ControlEvent::SessionConfigured { session, .. } => {
            Output::Conversation(wire::ConverseServerMessage {
                msg: Some(wire::converse_server_message::Msg::SessionCreated(session)),
            })
        }
        event @ (ControlEvent::Disconnected(_) | ControlEvent::PeerState { .. }) => {
            let (event, payload) = protocol::outgoing(event, id);
            Output::Event(wire::RtcWireEvent {
                r#type: event.into(),
                payload_json: payload.to_string(),
            })
        }
    }
}
