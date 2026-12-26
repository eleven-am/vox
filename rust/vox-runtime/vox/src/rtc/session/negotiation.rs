//! Negotiation and media for one peer, including ICE restarts on that peer.

mod media_state;
mod peer_updates;

pub(super) use peer_updates::PeerUpdate;

use std::{future::pending, sync::Arc};

use tokio::{
    sync::mpsc,
    task::{JoinError, JoinSet},
    time::{timeout, Instant},
};
use webrtc::{media_stream::track_remote::TrackRemote, peer_connection::RTCIceCandidateInit};

use super::{CONNECT_TIMEOUT, IO_TIMEOUT};
use crate::{
    access::Owner,
    conversation::Error,
    grpc::wire::{self, converse_client_message::Msg as Command},
    rtc::{
        echo::EchoCancellerSession,
        peer::{Peer, PeerEvent},
        ControlEvent, Rtc,
    },
};

const MAX_PENDING_CANDIDATES: usize = 256;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Path {
    Connecting,
    Connected,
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
    remote_candidates: Vec<(Option<u64>, Option<RTCIceCandidateInit>)>,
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
}

impl Connection {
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

    pub(super) fn standby() -> Self {
        Self {
            media: Media::Standby,
            ..Self::new()
        }
    }

    pub(super) fn take_candidates(
        &mut self,
        generation: Option<u64>,
    ) -> Vec<(Option<u64>, Option<RTCIceCandidateInit>)> {
        let mut future = Vec::new();
        self.remote_candidates.retain(|candidate| {
            if candidate.0 >= generation {
                future.push(candidate.clone());
                false
            } else {
                true
            }
        });
        future
    }

    pub(super) fn set_candidates(
        &mut self,
        candidates: Vec<(Option<u64>, Option<RTCIceCandidateInit>)>,
    ) {
        self.remote_candidates = candidates;
    }

    pub(super) fn generation(&self) -> Option<u64> {
        self.peer.as_ref().and_then(|peer| peer.generation)
    }

    pub(super) fn awaiting_connection(&self) -> bool {
        self.peer.is_some() && self.path == Path::Connecting
    }

    pub(super) fn is_connected(&self) -> bool {
        self.path == Path::Connected
    }

    pub(super) fn connect_deadline(&self) -> Instant {
        self.connect_until
    }

    pub(super) async fn next_event(&mut self, accept_audio: bool) -> ConnectionEvent {
        tokio::select! {
            Some(event) = self.callbacks.recv() => ConnectionEvent::Peer(event),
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
                if generation.is_none()
                    || generation <= peer.generation
                    || (restarting && self.path == Path::Connecting)
                {
                    return Err(Error::Conflict("Invalid RTC negotiation generation".into()));
                }
                let answer = peer.reoffer(description, generation, rtc.network).await?;
                if restarting {
                    self.path = Path::Restarting;
                }
                answer
            }
            None if !restarting => {
                let (callback, callbacks) = mpsc::channel(128);
                let ice = rtc.registry.server_ice(owner)?;
                let (peer, answer) =
                    Peer::answer(description, generation, ice, rtc.network, callback).await?;
                self.peer = Some(peer);
                self.callbacks = callbacks;
                self.connect_until = Instant::now() + CONNECT_TIMEOUT;
                answer
            }
            None => return Err(Error::Conflict("An initial RTC offer is required".into())),
        };
        if let Some(peer) = &self.peer {
            for (candidate_generation, candidate) in std::mem::take(&mut self.remote_candidates) {
                if candidate_generation == generation {
                    peer.add_candidate(candidate).await?;
                } else if candidate_generation > generation {
                    self.remote_candidates
                        .push((candidate_generation, candidate));
                }
            }
        }
        Ok(ControlEvent::Answer { answer, generation })
    }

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
        self.remote_candidates.push((generation, candidate));
        Ok(())
    }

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
