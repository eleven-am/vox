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
mod voices;

use std::sync::Arc;

use isis_sdk::{Gate, Issuer};

pub use caller::{Owner, Principal, Refusal, RefusalKind};
pub use deadline::{Deadline, Expired};
pub use gate::{Admission, Keys, Settings, SettingsError, DEFAULT_ISSUER};
pub(crate) use scope::Rule;
pub use scope::Scope;
pub use ticket::{Ticket, Tickets, TicketsFull};

#[cfg(test)]
pub(crate) use scope::HTTP_ROUTES;
pub(crate) use scope::{grpc_rule, http_rule};

/// The one place that decides whether a request may proceed: it holds the
/// ISIS gate, or none when the server runs open on loopback, and the socket
/// tickets it issued. Clones share the same keys and tickets.
#[derive(Clone)]
pub struct Access {
    mode: Arc<Mode>,
    tickets: Tickets,
}

impl Access {
    /// The socket tickets this access issued and has not yet seen redeemed.
    pub fn tickets(&self) -> &Tickets {
        &self.tickets
    }
}

enum Mode {
    Open,
    Isis { issuer: Issuer, gate: Gate },
}
