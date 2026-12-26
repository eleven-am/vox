//! ISIS identities, operation capabilities, and single-use socket tickets.
//!
//! Every transport asks [`Access`] to verify the signed `x-isis-assertion`
//! and require its operation's capability. A loopback server without ISIS
//! admits everyone as an anonymous caller.

mod caller;
mod gate;
mod keys;
mod scope;
#[cfg(test)]
pub(crate) mod testing;
mod ticket;
mod voices;

use std::sync::Arc;

use isis_sdk::{tower::GateLayer, Issuer};

pub use caller::{Owner, Principal, Refusal, RefusalKind};
pub use gate::{Admission, Settings, SettingsError, DEFAULT_ISSUER};
pub use keys::Keys;
pub use scope::Capability;
pub(crate) use scope::Rule;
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
    /// Announces the server's admission mode and checks key availability for ISIS.
    pub async fn announce(&self) {
        match &*self.mode {
            Mode::Open => {
                tracing::info!("Serving without authentication on a loopback address");
            }
            Mode::Isis { issuer, .. } => keys::announce(issuer).await,
        }
    }

    /// The socket tickets this access issued and has not yet seen redeemed.
    pub fn tickets(&self) -> &Tickets {
        &self.tickets
    }
}

enum Mode {
    Open,
    Isis { issuer: Issuer, gate: GateLayer },
}
