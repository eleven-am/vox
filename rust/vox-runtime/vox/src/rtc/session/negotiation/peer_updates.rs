//! Updates session transport state from typed WebRTC callbacks.

use std::{sync::Arc, time::Duration};

use tokio::time::Instant;

use webrtc::peer_connection::RTCIceConnectionState;

use crate::rtc::{media::Playout, peer::PeerEvent, ControlEvent};

use super::{super::browser::Browser, Connection, Media, Path};

/// The loss reason used when the retained peer's ICE path cannot carry control.
pub(in crate::rtc::session) const OLD_ICE_PATH_LOST: &str = "Old RTC ICE path lost";
pub(in crate::rtc::session) const ICE_DISCONNECT_GRACE: Duration = Duration::from_secs(1);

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
    /// The loss reason if this update leaves the peer unable to carry control.
    pub(in crate::rtc::session) fn path_loss(&self) -> Option<&'static str> {
        match self {
            Self::PathLost { failure, .. } => Some(failure.unwrap_or(OLD_ICE_PATH_LOST)),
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
            RTCIceConnectionState::Disconnected => {
                if self.path == Path::Connected {
                    self.path = Path::Disconnecting {
                        deadline: Instant::now() + ICE_DISCONNECT_GRACE,
                    };
                }
                PeerUpdate::Report(report)
            }
            RTCIceConnectionState::Failed | RTCIceConnectionState::Closed => {
                self.lose_path();
                PeerUpdate::PathLost {
                    report,
                    failure: None,
                }
            }
            RTCIceConnectionState::Connected | RTCIceConnectionState::Completed => {
                if matches!(
                    self.path,
                    Path::Disconnecting { .. } | Path::Interrupted | Path::Restarting
                ) {
                    self.path = Path::Connected;
                }
                PeerUpdate::Report(report)
            }
            _ => PeerUpdate::Report(report),
        }
    }
}
