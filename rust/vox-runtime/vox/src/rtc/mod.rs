mod bundle;
mod echo;
mod grpc;
mod ice;
mod media;
mod peer;
mod pond;
mod protocol;
mod registry;
mod session;

use std::{io, net::SocketAddr, sync::Arc};

use tokio::sync::mpsc;
use vox_stt::SmartTurn;
use webrtc::peer_connection::RTCIceCandidateInit;

use self::{protocol::ApplicationEvent, registry::Registry};
use crate::{conversation::Error, grpc::wire, Vox};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Control {
    PondSocket,
    Grpc,
}

enum ControlCommand {
    Offer(wire::RtcControlOffer),
    Candidate {
        candidate: Option<RTCIceCandidateInit>,
        generation: Option<u64>,
    },
    Close(String),
    ToBrowser(ApplicationEvent),
    Conversation(wire::converse_client_message::Msg),
}

enum ControlEvent {
    Attached,
    Answer {
        answer: wire::RtcSessionDescription,
        generation: Option<u64>,
    },
    Candidate {
        candidate: Option<RTCIceCandidateInit>,
        generation: Option<u64>,
    },
    PeerState {
        event: &'static str,
        state: String,
        generation: Option<u64>,
    },
    Error {
        code: &'static str,
        message: String,
        recoverable: bool,
        generation: Option<u64>,
    },
    Disconnected(String),
    Closed(String),
    FromBrowser(ApplicationEvent),
    Conversation(wire::converse_server_message::Msg),
    SessionConfigured {
        session: wire::ConversationSessionCreated,
        speech_context: bool,
        word_timestamps: bool,
    },
}

impl ControlCommand {
    /// The negotiation generation an offer or candidate refers to.
    fn generation(&self) -> Option<u64> {
        match self {
            Self::Offer(offer) => offer.generation,
            Self::Candidate { generation, .. } => *generation,
            _ => None,
        }
    }
}

impl ControlEvent {
    /// A signaling error for `generation`: `session_failed` when the session
    /// ends, otherwise the [`recoverable_code`] of what went wrong.
    fn error(error: Error, recoverable: bool, generation: Option<u64>) -> Self {
        Self::Error {
            code: if recoverable {
                recoverable_code(&error)
            } else {
                "session_failed"
            },
            message: error.message().to_owned(),
            recoverable,
            generation,
        }
    }
}

/// The code of a failed control command that leaves the session running:
/// `command_invalid` when the client must correct its request, and
/// `command_failed` when the server could not carry out a valid one.
fn recoverable_code(error: &Error) -> &'static str {
    if error.client_correctable() {
        "command_invalid"
    } else {
        "command_failed"
    }
}

/// WebRTC and PCM conversation sessions, controlled over PondSocket or gRPC.
pub struct Rtc {
    vox: Arc<Vox>,
    smart_turn: SmartTurn,
    registry: Registry,
    udp: SocketAddr,
}

impl Rtc {
    /// Reads the UDP bind address and ICE settings from `VOX_RTC_*`.
    pub fn from_env(vox: Arc<Vox>, smart_turn: SmartTurn) -> io::Result<Arc<Self>> {
        let udp = std::env::var("VOX_RTC_UDP_BIND")
            .unwrap_or_else(|_| "0.0.0.0:0".into())
            .parse()
            .map_err(|_| io::Error::other("Invalid VOX_RTC_UDP_BIND"))?;
        Ok(Arc::new(Self {
            vox,
            smart_turn,
            udp,
            registry: Registry::new(ice::Ice::from_env()?),
        }))
    }

    /// The PondSocket HTTP routes, requiring `key` when set.
    pub async fn router(self: &Arc<Self>, key: Option<String>) -> io::Result<axum::Router> {
        pond::router(self.clone(), key).await
    }

    /// The gRPC `RtcService`, requiring `key` when set.
    pub(crate) fn grpc(
        self: &Arc<Self>,
        key: Option<String>,
    ) -> wire::rtc_service_server::RtcServiceServer<grpc::Service> {
        wire::rtc_service_server::RtcServiceServer::new(grpc::Service::new(self.clone(), key))
    }

    fn attach(self: &Arc<Self>, id: &str, control: Control) -> Result<Call, Error> {
        Ok(self.start(id, self.registry.attach(id, control)?))
    }

    fn start(self: &Arc<Self>, id: &str, attachment: registry::Attachment) -> Call {
        let (commands, input) = mpsc::channel(16);
        let (output, events) = mpsc::channel(32);
        tokio::spawn(session::run(
            self.clone(),
            id.to_owned(),
            attachment,
            input,
            output,
        ));
        Call { commands, events }
    }
}

struct Call {
    commands: mpsc::Sender<ControlCommand>,
    events: mpsc::Receiver<ControlEvent>,
}
