//! Offer/answer negotiation, trickle ICE and peer connection events.

use std::sync::Arc;

use tokio::{
    sync::mpsc,
    time::{timeout, Instant},
};
use webrtc::peer_connection::RTCIceCandidateInit;

use super::{browser::receive_browser, Session, CONNECT_TIMEOUT, IO_TIMEOUT};
use crate::{
    conversation::Error,
    grpc::wire,
    rtc::{
        echo::EchoCancellerSession,
        media,
        peer::{Peer, PeerEvent},
        ControlEvent,
    },
};

const MAX_PENDING_CANDIDATES: usize = 256;

impl Session {
    /// Answers an offer for a new peer, or a restart with a newer generation,
    /// applying the candidates that arrived for it and replacing the previous
    /// peer and its media tasks.
    pub(super) async fn offer(&mut self, offer: wire::RtcControlOffer) -> Result<(), Error> {
        let generation = offer.generation;
        match self.peer.as_ref() {
            None if !offer.restart => (),
            Some(peer) if offer.restart && generation.is_some() && generation > peer.generation => {
                ()
            }
            _ => return Err(Error::Conflict("Invalid RTC negotiation generation".into())),
        }
        let description = offer
            .offer
            .ok_or_else(|| Error::Invalid("Missing RTC offer".into()))?;
        let ice = self.rtc.registry.server_ice()?;
        let (callback, callbacks) = mpsc::channel(128);
        let (peer, answer) =
            Peer::answer(description, generation, ice, self.rtc.network, callback).await?;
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
        self.playout.sender_aborted();
        self.callbacks = callbacks;
        self.data = None;
        self.data_open = false;
        self.echo = Some(Arc::new(EchoCancellerSession::new()));
        self.microphone = false;
        let (record, rec) = mpsc::channel(16);
        self.record = record;
        self.rec = rec;
        let (browser_message, browser_messages) = mpsc::channel(16);
        self.browser_message = browser_message;
        self.browser_messages = browser_messages;
        self.connected = false;
        self.connect_until = Instant::now() + CONNECT_TIMEOUT;
        let previous = self.peer.replace(peer);
        let published = self
            .publish(ControlEvent::Answer { answer, generation })
            .await;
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
                    self.playout.clone(),
                    peer.output(),
                    peer.ssrc,
                    peer.payload_type,
                    echo.clone(),
                ));
            }
            PeerEvent::Connected { .. } => (),
            PeerEvent::Candidate { candidate, .. } => {
                self.publish(ControlEvent::Candidate {
                    candidate,
                    generation,
                })
                .await?
            }
            PeerEvent::State { event, state, .. } => {
                self.publish(ControlEvent::PeerState {
                    event,
                    state,
                    generation,
                })
                .await?
            }
            PeerEvent::Track { track, .. } if !self.microphone => {
                self.microphone = true;
                self.media_tasks.spawn(media::receive_audio(
                    track,
                    self.record.clone(),
                    echo.clone(),
                ));
            }
            PeerEvent::Track { .. } => (),
            PeerEvent::Data { channel, .. } if self.data.is_none() => {
                self.media_tasks.spawn(receive_browser(
                    channel.clone(),
                    self.browser_message.clone(),
                ));
                self.data = Some(channel);
            }
            PeerEvent::Data { .. } => (),
            PeerEvent::Closed { reason, .. } => return Ok(Some(reason)),
        }
        Ok(None)
    }
}
