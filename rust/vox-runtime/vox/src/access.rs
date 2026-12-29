//! ISIS identities and operation capabilities.
//!
//! Every transport asks [`Access`] to verify a gateway assertion or direct Bearer token
//! and require its operation's capability. A loopback server without ISIS
//! admits everyone as an anonymous caller.

mod caller;
mod gate;
mod keys;
mod scope;
#[cfg(test)]
pub(crate) mod testing;
mod voices;

use std::sync::Arc;

use isis_sdk::{tower::GateLayer, Issuer, Resource};

pub use caller::{Owner, Principal, Refusal, RefusalKind};
pub use gate::{Admission, Settings, SettingsError, DEFAULT_ISSUER};
pub use keys::Keys;
pub use scope::Capability;
pub(crate) use scope::Rule;

#[cfg(test)]
pub(crate) use scope::HTTP_ROUTES;
pub(crate) use scope::{grpc_rule, http_rule};

/// Verifies ISIS identities and admits callers to operations. On an open
/// loopback server, calls are admitted as anonymous.
#[derive(Clone)]
pub struct Access {
    mode: Arc<Mode>,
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

    /// The ISIS audience, which is the protected public origin when ISIS is configured.
    pub(crate) fn audience(&self) -> Option<&str> {
        match &*self.mode {
            Mode::Open => None,
            Mode::Isis { audience, .. } => Some(audience),
        }
    }
}

enum Mode {
    Open,
    Isis {
        issuer: Issuer,
        gate: GateLayer,
        resource: Box<Resource>,
        audience: String,
    },
}
