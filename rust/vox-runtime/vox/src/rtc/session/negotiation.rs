//! The session's peer connection: offer/answer negotiation, trickle ICE,
//! peer connection events and the media tasks of the current peer.

use std::{future::pending, sync::Arc};

use tokio::{
    sync::mpsc,
    task::{JoinError, JoinSet},
    time::{timeout, Instant},
};
use webrtc::peer_connection::RTCIceCandidateInit;

use super::{browser::Browser, send, CONNECT_TIMEOUT, IO_TIMEOUT};
use crate::{
    access::Owner,
    conversation::Error,
    grpc::wire::{self, converse_client_message::Msg as Command},
    rtc::{
        echo::EchoCancellerSession,
        media::{self, Playout},
        peer::{Peer, PeerEvent},
        ControlEvent, Rtc,
    },
};

const MAX_PENDING_CANDIDATES: usize = 256;

/// The current peer, the candidates waiting for a negotiation not yet
/// answered, and the media tasks and microphone audio of the current peer.
pub(super) struct Connection {
    peer: Option<Peer>,
    connected: bool,
    connect_until: Instant,
    remote_candidates: Vec<(Option<u64>, Option<RTCIceCandidateInit>)>,
    callbacks: mpsc::Receiver<PeerEvent>,
    echo: Option<Arc<EchoCancellerSession>>,
    microphone: bool,
    media_tasks: JoinSet<Result<(), Error>>,
    microphone_audio: mpsc::Receiver<Command>,
    microphone_sender: mpsc::Sender<Command>,
}

/// What the connection produced for the session loop.
pub(super) enum ConnectionEvent {
    /// An event of a peer connection.
    Peer(PeerEvent),
    /// Microphone audio of the current peer, as a conversation command.
    Microphone(Command),
    /// A media task ended; a failure ends the session.
    MediaStopped(Result<(), Error>),
}

impl Connection {
    /// A connection with no peer, which must connect within the connect timeout.
    pub(super) fn new() -> Self {
        let (_, callbacks) = mpsc::channel(1);
        let (microphone_sender, microphone_audio) = mpsc::channel(16);
        Self {
            peer: None,
            connected: false,
            connect_until: Instant::now() + CONNECT_TIMEOUT,
            remote_candidates: Vec::new(),
            callbacks,
            echo: None,
            microphone: false,
            media_tasks: JoinSet::new(),
            microphone_audio,
            microphone_sender,
        }
    }

    /// The negotiation generation of the current peer connection, if any.
    pub(super) fn generation(&self) -> Option<u64> {
        self.peer.as_ref().and_then(|peer| peer.generation)
    }

    /// Whether a peer was answered but has not connected yet.
    pub(super) fn awaiting_connection(&self) -> bool {
        self.peer.is_some() && !self.connected
    }

    /// When the session fails if it has not connected.
    pub(super) fn connect_deadline(&self) -> Instant {
        self.connect_until
    }

    /// The next peer event, microphone packet or media task end; microphone
    /// audio is taken only while `accept_audio`.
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

    /// Answers an offer for a new peer, or a restart with a newer generation,
    /// applying the candidates that arrived for it and replacing the previous
    /// peer, its media tasks and its data channel.
    pub(super) async fn offer(
        &mut self,
        rtc: &Rtc,
        offer: wire::RtcControlOffer,
        browser: &mut Browser,
        playout: &Playout,
        output: &mpsc::Sender<ControlEvent>,
        owner: &Owner,
    ) -> Result<(), Error> {
        let generation = offer.generation;
        match self.peer.as_ref() {
            None if !offer.restart => (),
            Some(peer) if offer.restart && generation.is_some() && generation > peer.generation => {
            }
            _ => return Err(Error::Conflict("Invalid RTC negotiation generation".into())),
        }
        let description = offer
            .offer
            .ok_or_else(|| Error::Invalid("Missing RTC offer".into()))?;
        let ice = rtc.registry.server_ice(owner)?;
        let (callback, callbacks) = mpsc::channel(128);
        let (peer, answer) =
            Peer::answer(description, generation, ice, rtc.network, callback).await?;
        let candidates = std::mem::take(&mut self.remote_candidates);
        for (candidate_generation, candidate) in candidates {
            if candidate_generation == generation {
                if let Err(error) = peer.add_candidate(candidate).await {
                    peer.close().await;
                    return Err(error);
                }
            } else if candidate_generation > generation {
                self.remote_candidates
                    .push((candidate_generation, candidate));
            }
        }
        self.media_tasks.abort_all();
        while self.media_tasks.join_next().await.is_some() {}
        playout.sender_aborted();
        self.callbacks = callbacks;
        browser.detach();
        self.echo = Some(Arc::new(EchoCancellerSession::new()));
        self.microphone = false;
        let (microphone_sender, microphone_audio) = mpsc::channel(16);
        self.microphone_sender = microphone_sender;
        self.microphone_audio = microphone_audio;
        self.connected = false;
        self.connect_until = Instant::now() + CONNECT_TIMEOUT;
        let previous = self.peer.replace(peer);
        let published = send(output, ControlEvent::Answer { answer, generation }).await;
        if let Some(peer) = previous {
            let _ = timeout(IO_TIMEOUT, peer.close()).await;
        }
        published
    }

    /// Applies a remote candidate to the peer of its generation, drops one for
    /// an older generation, and queues one for a negotiation not yet answered.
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

    /// Applies an event of the current peer: starts media and the data channel
    /// and forwards ICE and state reports. Returns the close reason when the
    /// peer closed.
    pub(super) async fn peer_event(
        &mut self,
        event: PeerEvent,
        browser: &mut Browser,
        playout: &Arc<Playout>,
        output: &mpsc::Sender<ControlEvent>,
    ) -> Result<Option<&'static str>, Error> {
        let Some(peer) = &self.peer else {
            return Ok(None);
        };
        let generation = match &event {
            PeerEvent::Candidate { generation, .. }
            | PeerEvent::Track { generation, .. }
            | PeerEvent::Data { generation, .. }
            | PeerEvent::Connected { generation }
            | PeerEvent::State { generation, .. }
            | PeerEvent::Closed { generation, .. } => *generation,
        };
        if peer.generation != generation {
            return Ok(None);
        }
        let echo = self
            .echo
            .as_ref()
            .ok_or_else(|| Error::Internal("RTC peer audio was not initialized".into()))?;
        match event {
            PeerEvent::Connected { .. } if !self.connected => {
                self.connected = true;
                self.media_tasks.spawn(media::send_audio(
                    playout.clone(),
                    peer.output(),
                    peer.ssrc,
                    peer.payload_type,
                    echo.clone(),
                ));
            }
            PeerEvent::Connected { .. } => (),
            PeerEvent::Candidate { candidate, .. } => {
                send(
                    output,
                    ControlEvent::Candidate {
                        candidate,
                        generation,
                    },
                )
                .await?
            }
            PeerEvent::State { event, state, .. } => {
                send(
                    output,
                    ControlEvent::PeerState {
                        event,
                        state,
                        generation,
                    },
                )
                .await?
            }
            PeerEvent::Track { track, .. } if !self.microphone => {
                self.microphone = true;
                self.media_tasks.spawn(media::receive_audio(
                    track,
                    self.microphone_sender.clone(),
                    echo.clone(),
                ));
            }
            PeerEvent::Track { .. } => (),
            PeerEvent::Data { channel, .. } => {
                if let Some(receiver) = browser.attach(channel) {
                    self.media_tasks.spawn(receiver);
                }
            }
            PeerEvent::Closed { reason, .. } => return Ok(Some(reason)),
        }
        Ok(None)
    }

    /// Stops the media tasks and closes the current peer.
    pub(super) async fn close(&mut self) {
        self.media_tasks.abort_all();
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
