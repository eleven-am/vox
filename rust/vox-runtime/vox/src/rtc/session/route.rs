//! The PondSocket attachment and handoff share one atomic state.

use std::{future::pending, time::Duration};

use tokio::{
    sync::watch,
    time::{sleep_until, Instant},
};

use crate::rtc::pond::ChannelSocket;

mod phase;

pub(super) use phase::{Handoff, PriorPath, RouteEnd};
pub(in crate::rtc) use phase::{RestartStage, SocketPhase};

const RESCUE_GRACE: Duration = Duration::from_secs(15);
const RESCUE_RESTART_TIMEOUT: Duration = Duration::from_secs(15);

struct State {
    phase: SocketPhase,
    socket: Option<ChannelSocket>,
}

impl State {
    fn attached_to(&self, user: &str) -> bool {
        self.socket
            .as_ref()
            .is_some_and(|socket| socket.user() == user)
    }
}

/// Shares the phase and the sole attached PondSocket between joins and the session.
#[derive(Clone)]
pub(in crate::rtc) struct SocketControl(watch::Sender<State>);

impl SocketControl {
    /// Installs the initial setup socket.
    pub(in crate::rtc) fn new(socket: ChannelSocket) -> Self {
        Self(
            watch::channel(State {
                phase: SocketPhase::Setup,
                socket: Some(socket),
            })
            .0,
        )
    }

    /// The current routing phase.
    pub(in crate::rtc) fn phase(&self) -> SocketPhase {
        self.0.borrow().phase
    }

    /// The attachment that completed admission, if it is still present.
    pub(in crate::rtc) fn socket(&self) -> Option<ChannelSocket> {
        let state = self.0.borrow();
        if matches!(
            state.phase,
            SocketPhase::Restart {
                stage: RestartStage::Joining,
                ..
            }
        ) {
            return None;
        }
        state.socket.clone()
    }

    /// Reserves a rescue socket and replaces the grace clock atomically.
    pub(in crate::rtc) fn reserve(&self, socket: ChannelSocket, now: Instant) -> bool {
        self.0.send_if_modified(|state| {
            let Some(restart) = state.phase.restart(now).filter(|_| state.socket.is_none()) else {
                return false;
            };
            state.phase = restart;
            state.socket = Some(socket);
            true
        })
    }

    /// Makes a reserved socket usable after the transport acknowledges its join.
    pub(in crate::rtc) fn confirm(&self, user: &str) -> bool {
        self.0.send_if_modified(|state| {
            if !state.attached_to(user) {
                return false;
            }
            match &mut state.phase {
                SocketPhase::Restart { deadline, stage }
                    if *stage == RestartStage::Joining && Instant::now() < *deadline =>
                {
                    *stage = RestartStage::AwaitingOffer;
                    true
                }
                _ => false,
            }
        })
    }

    /// Releases the matching socket without affecting a replacement attachment.
    pub(in crate::rtc) fn detach(&self, user: &str) {
        self.0.send_if_modified(|state| {
            if !state.attached_to(user) {
                return false;
            }
            state.socket = None;
            state.phase = match state.phase {
                SocketPhase::Restart { deadline, .. } => SocketPhase::Retry { deadline },
                SocketPhase::Answered => SocketPhase::AwaitingRejoin {
                    deadline: Instant::now() + RESCUE_GRACE,
                },
                phase => phase,
            };
            true
        });
    }

    /// Starts the rescue clock or reports that a recovery is already in progress.
    pub(super) fn start_or_continue_recovery(&self) -> bool {
        let mut recovering = false;
        self.0.send_if_modified(|state| {
            recovering = state.phase.is_recovering();
            if state.phase != SocketPhase::DataChannel {
                return false;
            }
            state.phase = SocketPhase::Rescue {
                deadline: Instant::now() + RESCUE_GRACE,
            };
            recovering = true;
            true
        });
        recovering
    }

    /// Releases the setup or rescue socket whose data-channel handoff failed.
    pub(super) async fn release_failed_handoff(&self) {
        let mut failed = None;
        self.0.send_if_modified(|state| {
            if !matches!(state.phase, SocketPhase::Rescue { .. }) {
                return false;
            }
            failed = state.socket.take();
            failed.is_some()
        });
        if let Some(socket) = failed {
            socket.close().await;
        }
    }

    pub(super) fn in_band_restart(&self) {
        self.0.send_if_modified(|state| {
            if state.phase != SocketPhase::DataChannel {
                return false;
            }
            state.phase = SocketPhase::InBandRestart {
                deadline: Instant::now() + RESCUE_RESTART_TIMEOUT,
            };
            true
        });
    }

    pub(super) fn offered(&self) {
        self.0.send_if_modified(|state| match &mut state.phase {
            SocketPhase::Setup if state.socket.is_some() => {
                state.phase = SocketPhase::Answered;
                true
            }
            SocketPhase::Restart { stage, .. } if *stage == RestartStage::AwaitingOffer => {
                *stage = RestartStage::AwaitingPath;
                true
            }
            _ => false,
        });
    }

    /// Switches a ready path to data-channel control before its deadline.
    pub(super) fn handoff(&self) -> Handoff {
        let mut outcome = Handoff::None;
        self.0.send_if_modified(|state| {
            if state
                .phase
                .deadline()
                .is_some_and(|deadline| deadline <= Instant::now())
            {
                return false;
            }
            outcome = state.phase.ready();
            if outcome == Handoff::None {
                return false;
            }
            state.phase = SocketPhase::DataChannel;
            true
        });
        outcome
    }

    /// Rejects all later joins before teardown starts.
    pub(in crate::rtc) fn end(&self) {
        self.0.send_if_modified(|state| {
            if state.phase == SocketPhase::Ended {
                return false;
            }
            state.phase = SocketPhase::Ended;
            true
        });
    }

    /// Restores control on the old peer, or opens socket rescue immediately if it failed.
    pub(super) fn restore_after_replacement(&self, prior: PriorPath) {
        self.0.send_if_modified(|state| {
            if !matches!(
                state.phase,
                SocketPhase::InBandRestart { .. } | SocketPhase::DataChannel
            ) {
                return false;
            }
            state.phase = match prior {
                PriorPath::Usable => SocketPhase::DataChannel,
                PriorPath::Lost => SocketPhase::Rescue {
                    deadline: Instant::now() + RESCUE_GRACE,
                },
            };
            true
        });
    }

    fn expiry(&self, now: Instant) -> Option<RouteEnd> {
        let mut reason = None;
        self.0.send_if_modified(|state| {
            reason = match state.phase {
                SocketPhase::Setup if state.socket.is_none() => Some(RouteEnd::TransportClosed),
                SocketPhase::Ended => Some(RouteEnd::TransportClosed),
                SocketPhase::InBandRestart { deadline } if deadline <= now => {
                    state.phase = SocketPhase::DataChannel;
                    reason = Some(RouteEnd::RestartTimeout);
                    return true;
                }
                phase if phase.deadline().is_some_and(|deadline| deadline <= now) => {
                    Some(RouteEnd::RescueTimeout)
                }
                _ => None,
            };
            if reason.is_none() || state.phase == SocketPhase::Ended {
                return false;
            }
            state.phase = SocketPhase::Ended;
            true
        });
        reason
    }

    /// Watches the current deadline and commits an expiry before reporting it.
    pub(super) async fn wait_for_end(&self) -> RouteEnd {
        let mut changed = self.0.subscribe();
        loop {
            let deadline = changed.borrow_and_update().phase.deadline();
            if let Some(reason) = self.expiry(Instant::now()) {
                return reason;
            }
            tokio::select! {
                _ = changed.changed() => (),
                () = wait_for_deadline(deadline) => (),
            }
        }
    }
}

pub(super) async fn wait_for_deadline(deadline: Option<Instant>) {
    if let Some(deadline) = deadline {
        sleep_until(deadline).await;
    } else {
        pending().await
    }
}

#[cfg(test)]
mod tests;
