//! Short-lived, single-use tickets that let a browser open the RTC socket,
//! which cannot carry an ISIS credential.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use tokio::time::Instant;
use uuid::Uuid;

use super::caller::Owner;

/// How long a socket ticket may be redeemed after it is issued.
const TICKET_TTL: Duration = Duration::from_secs(60);

const MAX_OUTSTANDING: usize = 1024;

const MAX_OUTSTANDING_PER_OWNER: usize = 64;

/// A socket ticket and how long it stays valid.
#[derive(Debug)]
pub struct Ticket {
    /// The secret the browser presents when opening the socket.
    pub value: String,
    /// How long the ticket can still be redeemed.
    pub ttl: Duration,
}

/// Too many tickets, in all or for one caller, are waiting to be redeemed.
#[derive(Debug)]
pub struct TicketsFull;

struct Issued {
    owner: Owner,
    expires: Instant,
}

/// The tickets issued and not yet redeemed or expired.
#[derive(Clone, Default)]
pub struct Tickets {
    issued: Arc<Mutex<HashMap<String, Issued>>>,
}

impl Tickets {
    /// Issues a ticket that opens the socket for `owner`. Fails while
    /// [`MAX_OUTSTANDING`] unexpired tickets wait, or
    /// [`MAX_OUTSTANDING_PER_OWNER`] of them were issued to `owner`'s subject.
    pub fn issue(&self, owner: Owner) -> Result<Ticket, TicketsFull> {
        let now = Instant::now();
        let mut issued = self.issued.lock().unwrap_or_else(PoisonError::into_inner);
        issued.retain(|_, ticket| now < ticket.expires);
        let owned = issued
            .values()
            .filter(|ticket| ticket.owner.subject == owner.subject)
            .count();
        if issued.len() >= MAX_OUTSTANDING || owned >= MAX_OUTSTANDING_PER_OWNER {
            return Err(TicketsFull);
        }
        let value = format!("vxt_{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
        issued.insert(
            value.clone(),
            Issued {
                owner,
                expires: now + TICKET_TTL,
            },
        );
        Ok(Ticket {
            value,
            ttl: TICKET_TTL,
        })
    }

    /// Spends `value`, returning whom it was issued to. Fails for a ticket
    /// that is unknown, expired, or already spent.
    pub fn redeem(&self, value: &str) -> Option<Owner> {
        let issued = self
            .issued
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(value)?;
        (Instant::now() < issued.expires).then_some(issued.owner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::access::Deadline;

    fn owner(subject: &str) -> Owner {
        Owner {
            subject: subject.into(),
            deadline: Deadline::unbounded(),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ticket_is_spent_once_and_by_its_owner() {
        let tickets = Tickets::default();
        let ticket = tickets.issue(owner("alice")).unwrap();
        assert_eq!(ticket.ttl, TICKET_TTL);
        assert!(tickets.redeem("vxt_unknown").is_none());
        assert_eq!(tickets.redeem(&ticket.value).unwrap().subject, "alice");
        assert!(tickets.redeem(&ticket.value).is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn a_ticket_expires_after_its_lifetime() {
        let tickets = Tickets::default();
        let live = tickets.issue(owner("alice")).unwrap();
        let late = tickets.issue(owner("alice")).unwrap();
        tokio::time::advance(TICKET_TTL - Duration::from_secs(1)).await;
        assert!(tickets.redeem(&live.value).is_some());
        tokio::time::advance(Duration::from_secs(2)).await;
        assert!(tickets.redeem(&late.value).is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn outstanding_tickets_are_bounded_until_they_expire() {
        let tickets = Tickets::default();
        for caller in 0..MAX_OUTSTANDING {
            tickets.issue(owner(&format!("caller{caller}"))).unwrap();
        }
        assert!(tickets.issue(owner("alice")).is_err());
        tokio::time::advance(TICKET_TTL + Duration::from_secs(1)).await;
        assert!(tickets.issue(owner("alice")).is_ok());
    }

    #[tokio::test(start_paused = true)]
    async fn one_caller_cannot_hold_every_ticket() {
        let tickets = Tickets::default();
        for _ in 0..MAX_OUTSTANDING_PER_OWNER {
            tickets.issue(owner("alice")).unwrap();
        }
        assert!(tickets.issue(owner("alice")).is_err());
        assert!(tickets.issue(owner("bob")).is_ok());
        tokio::time::advance(TICKET_TTL + Duration::from_secs(1)).await;
        assert!(tickets.issue(owner("alice")).is_ok());
    }
}
