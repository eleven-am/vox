//! Negotiation and media for one peer, including ICE restarts on that peer.

mod peer_updates;

#[cfg(test)]
pub(super) use peer_updates::ICE_DISCONNECT_GRACE;
pub(super) use peer_updates::{PeerUpdate, OLD_ICE_PATH_LOST};

use std::{future::pending, sync::Arc};

use tokio::{
    sync::mpsc,
    task::{JoinError, JoinSet},
    time::{timeout, Instant},
};
use webrtc::{media_stream::track_remote::TrackRemote, peer_connection::RTCIceCandidateInit};

use super::{route::wait_for_deadline, CONNECT_TIMEOUT, IO_TIMEOUT};
use crate::{
    access::Owner,
    conversation::Error,
    grpc::wire::{self, converse_client_message::Msg as Command},
    rtc::{
        echo::EchoCancellerSession,
        media::{self, Playout},
        peer::{Peer, PeerEvent, PeerSetup},
        ControlEvent, Rtc,
    },
};

const MAX_PENDING_CANDIDATES: usize = 256;

/// One remote candidate or end-of-candidates marker, bound to its offer.
#[derive(Clone)]
pub(super) struct RemoteCandidate {
    generation: Option<u64>,
    value: Option<RTCIceCandidateInit>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Path {
    Connecting,
    Connected,
    Disconnecting { deadline: Instant },
    Interrupted,
    Restarting,
}

enum Media {
    Live,
    Standby,
}

/// The peer, its media tasks, and candidates for offers not yet answered.
pub(super) struct Connection {
    peer: Option<Peer>,
    path: Path,
    connect_until: Instant,
    remote_candidates: Vec<RemoteCandidate>,
    callbacks: mpsc::Receiver<PeerEvent>,
    echo: Arc<EchoCancellerSession>,
    media: Media,
    microphone: Option<Arc<dyn TrackRemote>>,
    media_tasks: JoinSet<Result<(), Error>>,
    microphone_audio: mpsc::Receiver<Command>,
    microphone_sender: mpsc::Sender<Command>,
}

pub(super) enum ConnectionEvent {
    Peer(PeerEvent),
    Microphone(Command),
    MediaStopped(Result<(), Error>),
    IceDisconnectTimedOut,
}

impl Connection {
    /// Creates a connection waiting for its initial offer.
    pub(super) fn new() -> Self {
        let (_, callbacks) = mpsc::channel(1);
        let (microphone_sender, microphone_audio) = mpsc::channel(16);
        Self {
            peer: None,
            path: Path::Connecting,
            connect_until: Instant::now() + CONNECT_TIMEOUT,
            remote_candidates: Vec::new(),
            callbacks,
            echo: Arc::new(EchoCancellerSession::new()),
            media: Media::Live,
            microphone: None,
            media_tasks: JoinSet::new(),
            microphone_audio,
            microphone_sender,
        }
    }

    #[cfg(test)]
    pub(super) async fn connected_for_test(generation: u64) -> Self {
        Self {
            path: Path::Connected,
            ..Self::connecting_for_test(generation).await
        }
    }

    #[cfg(test)]
    pub(super) async fn connecting_for_test(generation: u64) -> Self {
        let (events, callbacks) = mpsc::channel(8);
        Self {
            peer: Some(Peer::idle_for_test(events, generation).await),
            callbacks,
            ..Self::new()
        }
    }

    /// Creates a replacement whose media starts after the handoff.
    pub(super) fn standby() -> Self {
        Self {
            media: Media::Standby,
            ..Self::new()
        }
    }

    /// Moves candidates for this generation and later ones into the replacement.
    pub(super) fn take_candidates(&mut self, generation: Option<u64>) -> Vec<RemoteCandidate> {
        let mut future = Vec::new();
        self.remote_candidates.retain(|candidate| {
            if candidate.generation >= generation {
                future.push(candidate.clone());
                false
            } else {
                true
            }
        });
        future
    }

    /// Restores buffered candidates or installs them on a new peer.
    pub(super) fn set_candidates(&mut self, candidates: Vec<RemoteCandidate>) {
        self.remote_candidates = candidates;
    }

    /// The most recent offer answered by this peer.
    pub(super) fn generation(&self) -> Option<u64> {
        self.peer.as_ref().and_then(|peer| peer.generation)
    }

    /// Whether setup has answered its offer and still needs an ICE path.
    pub(super) fn awaiting_connection(&self) -> bool {
        self.peer.is_some() && self.path == Path::Connecting
    }

    /// Whether the peer has a connected ICE path.
    pub(super) fn is_connected(&self) -> bool {
        self.path == Path::Connected
    }

    /// Whether an existing control path is still usable during disconnect grace.
    pub(super) fn can_carry_control(&self) -> bool {
        matches!(self.path, Path::Connected | Path::Disconnecting { .. })
    }

    /// When the initial ICE connection must be established.
    pub(super) fn connect_deadline(&self) -> Instant {
        self.connect_until
    }

    /// Receives the next peer event, including expiry of a sustained ICE disconnect.
    pub(super) async fn next_event(&mut self, accept_audio: bool) -> ConnectionEvent {
        let disconnect_deadline = match self.path {
            Path::Disconnecting { deadline } => Some(deadline),
            _ => None,
        };
        tokio::select! {
            biased;
            Some(event) = self.callbacks.recv() => ConnectionEvent::Peer(event),
            () = wait_for_deadline(disconnect_deadline), if disconnect_deadline.is_some() => {
                self.lose_path();
                ConnectionEvent::IceDisconnectTimedOut
            },
            Some(result) = self.media_tasks.join_next(), if !self.media_tasks.is_empty() => {
                ConnectionEvent::MediaStopped(media_result(result))
            },
            Some(audio) = self.microphone_audio.recv(), if accept_audio => ConnectionEvent::Microphone(audio),
            else => pending().await,
        }
    }

    /// Answers on the existing peer, keeping its media tasks and SCTP channel during restart.
    pub(super) async fn offer(
        &mut self,
        rtc: &Rtc,
        offer: wire::RtcControlOffer,
        owner: &Owner,
    ) -> Result<ControlEvent, Error> {
        let generation = offer.generation;
        let restarting = offer.restart;
        let description = offer
            .offer
            .ok_or_else(|| Error::Invalid("Missing RTC offer".into()))?;
        let answer = match self.peer.as_mut() {
            Some(peer) => {
                if generation.is_none() || generation <= peer.generation {
                    return Err(Error::Conflict("Invalid RTC negotiation generation".into()));
                }
                let answer = peer.reoffer(description, generation, rtc.network).await?;
                if restarting && self.path != Path::Connecting {
                    self.path = Path::Restarting;
                }
                answer
            }
            None if !restarting => {
                let (callback, callbacks) = mpsc::channel(128);
                let ice = rtc.registry.server_ice(owner)?;
                let setup = PeerSetup {
                    generation,
                    ice,
                    network: rtc.network,
                    events: callback,
                };
                let (peer, answer) = Peer::answer(description, setup).await?;
                self.peer = Some(peer);
                self.callbacks = callbacks;
                self.connect_until = Instant::now() + CONNECT_TIMEOUT;
                answer
            }
            None => return Err(Error::Conflict("An initial RTC offer is required".into())),
        };
        if let Some(peer) = &self.peer {
            for candidate in std::mem::take(&mut self.remote_candidates) {
                if candidate.generation == generation {
                    peer.add_candidate(candidate.value).await?;
                } else if candidate.generation > generation {
                    self.remote_candidates.push(candidate);
                }
            }
        }
        Ok(ControlEvent::Answer { answer, generation })
    }

    /// Applies a current candidate or buffers it for a future offer.
    pub(super) async fn candidate(
        &mut self,
        candidate: Option<RTCIceCandidateInit>,
        generation: Option<u64>,
    ) -> Result<(), Error> {
        if candidate
            .as_ref()
            .is_some_and(|candidate| candidate.candidate.len() > 4096)
        {
            return Err(Error::Invalid("RTC ICE candidate is too large".into()));
        }
        if let Some(peer) = self.peer.as_ref() {
            if peer.generation == generation {
                return peer.add_candidate(candidate).await;
            }
            if peer.generation > generation {
                return Ok(());
            }
        }
        if self.remote_candidates.len() >= MAX_PENDING_CANDIDATES {
            return Err(Error::Busy("Too many pending RTC ICE candidates".into()));
        }
        self.remote_candidates.push(RemoteCandidate {
            generation,
            value: candidate,
        });
        Ok(())
    }

    /// Records a lost path while preserving the original setup deadline.
    pub(super) fn lose_path(&mut self) {
        if self.path != Path::Connecting {
            self.path = Path::Interrupted;
        }
    }

    /// Starts media on the newly adopted path.
    pub(super) fn activate(&mut self, playout: &Arc<Playout>) {
        self.media = Media::Live;
        self.start_output(playout);
        if let Some(track) = &self.microphone {
            self.start_input(track.clone());
        }
    }

    fn start_output(&mut self, playout: &Arc<Playout>) {
        if let Some(peer) = &self.peer {
            self.media_tasks.spawn(media::send_audio(
                playout.clone(),
                peer.output(),
                peer.ssrc,
                peer.payload_type,
                self.echo.clone(),
            ));
        }
    }

    fn start_input(&mut self, track: Arc<dyn TrackRemote>) {
        self.media_tasks.spawn(media::receive_audio(
            track,
            self.microphone_sender.clone(),
            self.echo.clone(),
        ));
    }

    /// Stops the media tasks and closes the peer.
    pub(super) async fn close(&mut self) {
        self.media_tasks.shutdown().await;
        if let Some(peer) = self.peer.take() {
            let _ = timeout(IO_TIMEOUT, peer.close()).await;
        }
    }
}

fn media_result(result: Result<Result<(), Error>, JoinError>) -> Result<(), Error> {
    match result {
        Err(error) if error.is_cancelled() => Ok(()),
        Err(_) => Err(Error::Internal("RTC media task failed".into())),
        Ok(result) => result,
    }
}
