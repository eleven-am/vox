//! Who may call Vox: ISIS identities verified once, scopes decided in one
//! table, and the deadlines and tickets that follow from a caller's
//! credential.
//!
//! Every transport asks [`Access`] to admit a request against the [`Rule`]
//! the scope table gives its route or method. Only the signed
//! `x-isis-assertion` header is trusted; a server on a loopback address may
//! run without ISIS, which admits everyone as an anonymous caller.

mod caller;
mod deadline;
mod gate;
mod scope;
#[cfg(test)]
pub(crate) mod testing;
mod ticket;

use std::sync::Arc;

use isis_sdk::{Gate, Issuer};

pub use caller::{Owner, Principal, Refusal, OPEN_SUBJECT};
pub use deadline::{Deadline, Expired, STREAM_CAP};
pub use gate::{Keys, Settings, DEFAULT_ISSUER};
pub use scope::{Rule, Scope};
pub use ticket::{Ticket, TicketsFull, TICKET_TTL};

#[cfg(test)]
pub(crate) use scope::HTTP_ROUTES;
pub(crate) use scope::{grpc_rule, http_rule};

use ticket::Tickets;

/// The one place that decides whether a request may proceed: it holds the
/// ISIS gate, or none when the server runs open on loopback, and the socket
/// tickets it issued. Clones share the same keys and tickets.
#[derive(Clone)]
pub struct Access {
    mode: Arc<Mode>,
    tickets: Tickets,
}

enum Mode {
    Open,
    Isis { issuer: Issuer, gate: Gate },
}
