//! Control routing phases and their legal deadline transitions.

use tokio::time::Instant;

use super::RESCUE_RESTART_TIMEOUT;

/// The control route and, when bounded, the time its current phase ends.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::rtc) enum SocketPhase {
    Setup,
    Answered,
    AwaitingRejoin {
        deadline: Instant,
    },
    DataChannel,
    InBandRestart {
        deadline: Instant,
    },
    Rescue {
        deadline: Instant,
    },
    Retry {
        deadline: Instant,
    },
    Restart {
        deadline: Instant,
        stage: RestartStage,
    },
    Ended,
}

/// A joined rescue must submit an offer before it can complete a handoff.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::rtc) enum RestartStage {
    Joining,
    AwaitingOffer,
    AwaitingPath,
}

/// How the session reports a ready path after publishing to the data channel.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::rtc::session) enum Handoff {
    Socket,
    DataChannel,
    None,
}

impl SocketPhase {
    pub(super) fn deadline(self) -> Option<Instant> {
        match self {
            Self::AwaitingRejoin { deadline }
            | Self::Rescue { deadline }
            | Self::Retry { deadline }
            | Self::Restart { deadline, .. }
            | Self::InBandRestart { deadline } => Some(deadline),
            _ => None,
        }
    }

    pub(in crate::rtc::session) fn uses_data_channel(self) -> bool {
        matches!(
            self,
            Self::DataChannel
                | Self::InBandRestart { .. }
                | Self::Rescue { .. }
                | Self::Retry { .. }
        )
    }

    pub(in crate::rtc::session) fn is_recovering(self) -> bool {
        matches!(
            self,
            Self::AwaitingRejoin { .. }
                | Self::Rescue { .. }
                | Self::Retry { .. }
                | Self::Restart { .. }
                | Self::InBandRestart { .. }
        )
    }

    pub(super) fn restart(self, now: Instant) -> Option<Self> {
        let deadline = match self {
            Self::AwaitingRejoin { deadline } | Self::Rescue { deadline } if now < deadline => {
                now + RESCUE_RESTART_TIMEOUT
            }
            Self::Retry { deadline } if now < deadline => deadline,
            _ => return None,
        };
        Some(Self::Restart {
            deadline,
            stage: RestartStage::Joining,
        })
    }

    pub(super) fn ready(self) -> Handoff {
        match self {
            Self::Setup
            | Self::Answered
            | Self::Restart {
                stage: RestartStage::AwaitingPath,
                ..
            } => Handoff::Socket,
            Self::Rescue { .. } | Self::InBandRestart { .. } => Handoff::DataChannel,
            _ => Handoff::None,
        }
    }
}

/// Whether the old peer can still carry control after abandoning a replacement.
#[derive(Clone, Copy)]
pub(in crate::rtc::session) enum PriorPath {
    Usable,
    Lost,
}

/// Why the route timer or setup connection woke the session.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::rtc::session) enum RouteEnd {
    TransportClosed,
    RescueTimeout,
    RestartTimeout,
}

impl RouteEnd {
    pub(in crate::rtc::session) fn reason(self) -> &'static str {
        match self {
            Self::TransportClosed => "transport_closed",
            Self::RescueTimeout => "rescue_timeout",
            Self::RestartTimeout => "restart_timeout",
        }
    }
}
