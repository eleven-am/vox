//! Opening an RTC session for a caller together with the ticket that lets the
//! caller's socket attach to it.

use crate::{
    access::{Owner, Ticket, Tickets, TicketsFull},
    conversation::Error,
    grpc::wire,
    rtc::{registry::Registry, Control},
};

/// A bootstrapped session and the ticket that opens its socket.
pub(super) struct Opened {
    pub(super) session: wire::RtcSessionBootstrap,
    pub(super) ticket: Ticket,
}

/// Why a session could not be opened.
pub(super) enum OpenError {
    /// The registry refused the session; no ticket was issued.
    Session(Error),
    /// The session was bootstrapped but too many tickets are waiting.
    TicketsFull,
}

/// Bootstraps a session for `owner` and then issues the ticket for its
/// socket, so a refused session never takes a ticket.
pub(super) fn open(
    registry: &Registry,
    tickets: &Tickets,
    browser_events: Option<bool>,
    owner: Owner,
) -> Result<Opened, OpenError> {
    let session = registry
        .create(Control::PondSocket, browser_events, &owner)
        .map_err(OpenError::Session)?;
    let ticket = tickets
        .issue(owner)
        .map_err(|TicketsFull| OpenError::TicketsFull)?;
    Ok(Opened { session, ticket })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{access::Deadline, rtc::ice::Ice};

    fn owner(subject: &str) -> Owner {
        Owner {
            subject: subject.into(),
            deadline: Deadline::unbounded(),
        }
    }

    fn open_for_alice(registry: &Registry, tickets: &Tickets) -> Result<Opened, OpenError> {
        open(registry, tickets, None, owner("alice"))
    }

    #[tokio::test]
    async fn a_refused_session_does_not_take_a_ticket() {
        let registry = Registry::new(Ice::default());
        let tickets = Tickets::default();
        while open_for_alice(&registry, &tickets).is_ok() {}
        for _ in 0..2048 {
            assert!(matches!(
                open_for_alice(&registry, &tickets),
                Err(OpenError::Session(Error::Busy(_)))
            ));
        }
        assert!(tickets.issue(owner("bob")).is_ok());
    }
}
