//! Peer connection callbacks, forwarded to the session as events tagged with
//! their negotiation generation.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};

use rtc::rtp_transceiver::rtp_sender::RtpCodecKind;
use tokio::sync::mpsc;
use webrtc::{
    data_channel::DataChannel,
    media_stream::track_remote::TrackRemote,
    peer_connection::{
        PeerConnectionEventHandler, RTCIceCandidateInit, RTCIceConnectionState,
        RTCIceGatheringState, RTCPeerConnectionIceEvent, RTCPeerConnectionState,
    },
};

/// What a peer connection of negotiation `generation` reported.
pub(in crate::rtc) enum PeerEvent {
    Candidate {
        generation: Option<u64>,
        candidate: Option<RTCIceCandidateInit>,
    },
    Track {
        generation: Option<u64>,
        track: Arc<dyn TrackRemote>,
    },
    Data {
        generation: Option<u64>,
        channel: Arc<dyn DataChannel>,
    },
    Connected {
        generation: Option<u64>,
    },
    State {
        event: &'static str,
        state: String,
        generation: Option<u64>,
    },
    IceState {
        state: RTCIceConnectionState,
        generation: Option<u64>,
    },
    Failed {
        generation: Option<u64>,
    },
    Closed {
        generation: Option<u64>,
        reason: &'static str,
    },
}

impl PeerEvent {
    pub(in crate::rtc) fn generation(&self) -> Option<u64> {
        match self {
            Self::Candidate { generation, .. }
            | Self::Track { generation, .. }
            | Self::Data { generation, .. }
            | Self::Connected { generation }
            | Self::State { generation, .. }
            | Self::IceState { generation, .. }
            | Self::Failed { generation }
            | Self::Closed { generation, .. } => *generation,
        }
    }
}

/// Forwards one peer's callbacks without blocking; when the session falls
/// behind, the peer is closed for backpressure once.
pub(super) struct Handler {
    events: mpsc::Sender<PeerEvent>,
    generation: Arc<Mutex<Option<u64>>>,
    overflow: AtomicBool,
}

impl Handler {
    /// A handler for the peer of negotiation `generation`.
    pub(super) fn new(events: mpsc::Sender<PeerEvent>, generation: Option<u64>) -> Self {
        Self {
            events,
            generation: Arc::new(Mutex::new(generation)),
            overflow: AtomicBool::new(false),
        }
    }

    pub(super) fn negotiation_generation(&self) -> Arc<Mutex<Option<u64>>> {
        self.generation.clone()
    }

    fn generation(&self) -> Option<u64> {
        *self
            .generation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn emit(&self, event: PeerEvent) {
        if self.events.try_send(event).is_err()
            && !self.events.is_closed()
            && !self.overflow.swap(true, Ordering::Relaxed)
        {
            let events = self.events.clone();
            let generation = self.generation();
            tokio::spawn(async move {
                let _ = events
                    .send(PeerEvent::Closed {
                        generation,
                        reason: "rtc_backpressure",
                    })
                    .await;
            });
        }
    }
}

#[async_trait::async_trait]
impl PeerConnectionEventHandler for Handler {
    async fn on_ice_candidate(&self, event: RTCPeerConnectionIceEvent) {
        match event.candidate.to_json() {
            Ok(mut candidate) => {
                candidate.sdp_mid = None;
                candidate.sdp_mline_index = Some(0);
                self.emit(PeerEvent::Candidate {
                    generation: self.generation(),
                    candidate: Some(candidate),
                });
            }
            Err(_) => self.emit(PeerEvent::Closed {
                generation: self.generation(),
                reason: "signaling_error",
            }),
        }
    }

    async fn on_ice_gathering_state_change(&self, state: RTCIceGatheringState) {
        self.emit(PeerEvent::State {
            event: "rtc.ice_gathering_state",
            state: state.to_string(),
            generation: self.generation(),
        });
        if state == RTCIceGatheringState::Complete {
            self.emit(PeerEvent::Candidate {
                generation: self.generation(),
                candidate: None,
            });
        }
    }

    async fn on_connection_state_change(&self, state: RTCPeerConnectionState) {
        self.emit(PeerEvent::State {
            event: "rtc.connection_state",
            state: state.to_string(),
            generation: self.generation(),
        });
        match state {
            RTCPeerConnectionState::Failed => self.emit(PeerEvent::Failed {
                generation: self.generation(),
            }),
            RTCPeerConnectionState::Closed => self.emit(PeerEvent::Closed {
                generation: self.generation(),
                reason: "peer_connection_closed",
            }),
            RTCPeerConnectionState::Connected => self.emit(PeerEvent::Connected {
                generation: self.generation(),
            }),
            _ => (),
        }
    }

    async fn on_ice_connection_state_change(&self, state: RTCIceConnectionState) {
        self.emit(PeerEvent::IceState {
            state,
            generation: self.generation(),
        });
    }

    async fn on_track(&self, track: Arc<dyn TrackRemote>) {
        if track.kind().await == RtpCodecKind::Audio {
            self.emit(PeerEvent::Track {
                generation: self.generation(),
                track,
            });
        }
    }

    async fn on_data_channel(&self, channel: Arc<dyn DataChannel>) {
        self.emit(PeerEvent::Data {
            generation: self.generation(),
            channel,
        });
    }
}
