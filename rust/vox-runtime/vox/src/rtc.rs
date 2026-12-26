//! WebRTC and PCM conversation sessions, controlled over PondSocket or gRPC.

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

use tokio::{
    sync::{mpsc, watch},
    time::Instant,
};
use vox_stt::SmartTurn;
use webrtc::peer_connection::RTCIceCandidateInit;

pub use self::ice::{Ice, TurnAuth};
use self::{peer::Network, protocol::ApplicationEvent, registry::Registry};
use crate::{
    access::{Access, Owner},
    conversation::Error,
    grpc::wire,
    Vox,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Control {
    PondSocket,
    Grpc,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SocketPhase {
    Setup,
    DataChannel,
    Rescue { deadline: Instant },
}

impl SocketPhase {
    fn can_rescue(self, now: Instant) -> bool {
        matches!(self, Self::Rescue { deadline } if now < deadline)
    }
}

struct SocketControl {
    phase: watch::Sender<SocketPhase>,
    attached: watch::Receiver<bool>,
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
    SocketReady,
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
    /// A signaling error for `generation`, coded by [`error_outcome`].
    fn error(error: Error, recoverable: bool, generation: Option<u64>) -> Self {
        let (code, recoverable) = error_outcome(&error, recoverable);
        Self::Error {
            code,
            message: error.message().to_owned(),
            recoverable,
            generation,
        }
    }
}

/// The method and path of every route the RTC socket adds to the HTTP
/// application.
#[cfg(test)]
pub(crate) fn socket_routes() -> std::collections::BTreeSet<(String, String)> {
    crate::http::declared_routes::declared_routes(&pond::routes())
}

/// The code of a control failure and whether the session remains usable.
///
/// A failure the caller reports as ending the session, or a closed session,
/// which can never carry out a retried command, is a non-recoverable
/// `session_failed`; any other failure has its [`recoverable_code`].
fn error_outcome(error: &Error, recoverable: bool) -> (&'static str, bool) {
    if recoverable && !matches!(error, Error::Closed(_)) {
        (recoverable_code(error), true)
    } else {
        ("session_failed", false)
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

/// Network settings for RTC sessions.
pub struct Settings {
    /// UDP address server peers bind for media.
    pub udp: SocketAddr,
    /// STUN and TURN servers.
    pub ice: Ice,
    /// Logs the WebRTC error kind of each failed peer negotiation step.
    pub trace_negotiation: bool,
}

/// WebRTC and PCM conversation sessions, controlled over PondSocket or gRPC.
pub struct Rtc {
    vox: Arc<Vox>,
    smart_turn: SmartTurn,
    registry: Registry,
    network: Network,
}

impl Rtc {
    /// Starts RTC sessions with `settings`. Fails when TURN URLs are
    /// configured without credentials, as checked by [`Ice::check`].
    pub fn new(vox: Arc<Vox>, smart_turn: SmartTurn, settings: Settings) -> io::Result<Arc<Self>> {
        settings.ice.check()?;
        Ok(Arc::new(Self {
            vox,
            smart_turn,
            network: Network {
                udp: settings.udp,
                trace_negotiation: settings.trace_negotiation,
            },
            registry: Registry::new(settings.ice),
        }))
    }

    /// The PondSocket HTTP routes, admitting callers through `access`:
    /// the authenticated caller creates and attaches to their own sessions.
    pub async fn router(self: &Arc<Self>, access: Access) -> io::Result<axum::Router> {
        pond::router(self.clone(), access).await
    }

    /// The gRPC `RtcService`; the admission layer authenticates its calls.
    pub(crate) fn grpc(
        self: &Arc<Self>,
    ) -> wire::rtc_service_server::RtcServiceServer<grpc::Service> {
        wire::rtc_service_server::RtcServiceServer::new(grpc::Service::new(self.clone()))
    }

    fn attach(self: &Arc<Self>, id: &str, control: Control, owner: &Owner) -> Result<Call, Error> {
        Ok(self.start(id, self.registry.attach(id, control, owner)?))
    }

    fn attach_pond(
        self: &Arc<Self>,
        id: &str,
        owner: &Owner,
        attached: watch::Receiver<bool>,
    ) -> Result<(Call, watch::Receiver<SocketPhase>), Error> {
        let attachment = self.registry.attach(id, Control::PondSocket, owner)?;
        let (phase, observed) = watch::channel(SocketPhase::Setup);
        let control = SocketControl { phase, attached };
        Ok((self.start_session(id, attachment, Some(control)), observed))
    }

    fn start(self: &Arc<Self>, id: &str, attachment: registry::Attachment) -> Call {
        self.start_session(id, attachment, None)
    }

    fn start_session(
        self: &Arc<Self>,
        id: &str,
        attachment: registry::Attachment,
        socket_control: Option<SocketControl>,
    ) -> Call {
        let (commands, input) = mpsc::channel(16);
        let (output, events) = mpsc::channel(32);
        tokio::spawn(session::run(
            self.clone(),
            id.to_owned(),
            attachment,
            input,
            output,
            socket_control,
        ));
        Call { commands, events }
    }
}

struct Call {
    commands: mpsc::Sender<ControlCommand>,
    events: mpsc::Receiver<ControlEvent>,
}
