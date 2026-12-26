//! Updates session transport state from typed WebRTC callbacks.

use std::sync::Arc;

use webrtc::peer_connection::RTCIceConnectionState;

use crate::rtc::{media::Playout, peer::PeerEvent, ControlEvent};

use super::{super::browser::Browser, Connection, Media, Path};

/// How a peer callback changes the session or what it publishes.
pub(in crate::rtc::session) enum PeerUpdate {
    None,
    Report(ControlEvent),
    PathLost {
        report: ControlEvent,
        failure: Option<&'static str>,
    },
    Ended(&'static str),
}

impl PeerUpdate {
    /// Whether the peer can no longer carry control during a replacement.
    pub(in crate::rtc::session) fn path_loss(&self) -> Option<&'static str> {
        match self {
            Self::PathLost { failure, .. } => Some(failure.unwrap_or("Old RTC ICE path lost")),
            Self::Ended(reason) => Some(reason),
            _ => None,
        }
    }
}

impl Connection {
    /// Applies current-generation peer callbacks and reports transport changes.
    pub(in crate::rtc::session) async fn peer_event(
        &mut self,
        event: PeerEvent,
        browser: &mut Browser,
        playout: &Arc<Playout>,
    ) -> PeerUpdate {
        let Some(peer) = &self.peer else {
            return PeerUpdate::None;
        };
        let generation = event.generation();
        if peer.generation != generation {
            return PeerUpdate::None;
        }
        match event {
            PeerEvent::Connected { .. } => {
                if self.path == Path::Connecting {
                    self.path = Path::Connected;
                    if matches!(self.media, Media::Live) {
                        self.start_output(playout);
                    }
                }
            }
            PeerEvent::Candidate { candidate, .. } => {
                return PeerUpdate::Report(ControlEvent::Candidate {
                    candidate,
                    generation,
                })
            }
            PeerEvent::State { event, state, .. } => {
                return PeerUpdate::Report(ControlEvent::PeerState {
                    event,
                    state,
                    generation,
                })
            }
            PeerEvent::IceState { state, .. } => return self.ice_state(state, generation),
            PeerEvent::Track { track, .. } if self.microphone.is_none() => {
                self.microphone = Some(track.clone());
                if matches!(self.media, Media::Live) {
                    self.start_input(track);
                }
            }
            PeerEvent::Track { .. } => (),
            PeerEvent::Data { channel, .. } => browser.attach(channel).await,
            PeerEvent::Failed { .. } => {
                self.lose_path();
                return PeerUpdate::PathLost {
                    report: ControlEvent::Disconnected("peer_connection_failed".into()),
                    failure: Some("peer_connection_failed"),
                };
            }
            PeerEvent::Closed { reason, .. } => {
                self.path = Path::Interrupted;
                return PeerUpdate::Ended(reason);
            }
        }
        PeerUpdate::None
    }

    fn ice_state(&mut self, state: RTCIceConnectionState, generation: Option<u64>) -> PeerUpdate {
        let report = ControlEvent::PeerState {
            event: "rtc.ice_connection_state",
            state: state.to_string(),
            generation,
        };
        match state {
            RTCIceConnectionState::Disconnected
            | RTCIceConnectionState::Failed
            | RTCIceConnectionState::Closed => {
                self.lose_path();
                PeerUpdate::PathLost {
                    report,
                    failure: None,
                }
            }
            RTCIceConnectionState::Connected | RTCIceConnectionState::Completed => {
                if matches!(self.path, Path::Interrupted | Path::Restarting) {
                    self.path = Path::Connected;
                }
                PeerUpdate::Report(report)
            }
            _ => PeerUpdate::Report(report),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rtc::{
        pond::ChannelSocket,
        session::route::{PriorPath, SocketControl, SocketPhase},
    };
    use tokio::time::Instant;

    #[tokio::test(start_paused = true)]
    async fn old_peer_ice_loss_allows_a_rescue_join_during_replacement() {
        let mut old = Connection {
            path: Path::Connected,
            ..Connection::new()
        };
        let route = SocketControl::new(ChannelSocket::for_test("setup"));
        route.handoff();
        route.detach("setup");
        route.in_band_restart();
        assert!(matches!(route.phase(), SocketPhase::InBandRestart { .. }));

        let loss = old.ice_state(RTCIceConnectionState::Disconnected, Some(1));
        assert!(loss.path_loss().is_some());
        assert!(!old.is_connected());
        route.restore_after_replacement(PriorPath::Lost);
        assert!(route.reserve(ChannelSocket::for_test("rescue"), Instant::now()));
    }
}
