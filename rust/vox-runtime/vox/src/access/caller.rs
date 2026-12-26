//! Verifying callers and checking their scopes.

use std::{fmt, net::IpAddr};

use axum::http::{HeaderMap, StatusCode};
use isis_sdk::{Caller, Credential, SubjectKind};

use super::{Access, Capability, Mode};

/// The subject of every caller of a server running without ISIS.
const OPEN_SUBJECT: &str = "anonymous";

/// Why a request was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The credential is missing, expired or invalid.
    Unauthenticated,
    /// The connection did not come from a trusted proxy, or a signed-in
    /// browser session sent an `Origin` that is not one of
    /// `VOX_CORS_ORIGINS` (checked only when that variable is set).
    UntrustedSource,
    /// The caller lacks a scope that grants this capability.
    MissingCapability(Capability),
    /// ISIS's signing keys are not loaded, so no credential can be checked.
    KeysUnavailable,
}

impl fmt::Display for Refusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unauthenticated => formatter.write_str("missing or invalid ISIS credential"),
            Self::UntrustedSource => {
                formatter.write_str("request did not come from a trusted proxy")
            }
            Self::MissingCapability(Capability::Read) => {
                formatter.write_str("a Vox scope is required")
            }
            Self::MissingCapability(capability) => {
                let mut scopes = capability.scope_names();
                write!(
                    formatter,
                    "scope {} is required",
                    scopes.next().unwrap_or_default()
                )
            }
            Self::KeysUnavailable => formatter.write_str("ISIS signing keys are not loaded"),
        }
    }
}

/// How a transport reports a [`Refusal`]; each transport maps it to its own
/// status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefusalKind {
    /// The caller must present a valid credential.
    Unauthenticated,
    /// The caller is known but may not do this.
    Forbidden,
    /// The caller cannot be checked right now.
    Unavailable,
}

impl Refusal {
    /// How a transport reports this refusal.
    pub fn kind(self) -> RefusalKind {
        match self {
            Self::Unauthenticated => RefusalKind::Unauthenticated,
            Self::UntrustedSource | Self::MissingCapability(_) => RefusalKind::Forbidden,
            Self::KeysUnavailable => RefusalKind::Unavailable,
        }
    }
}

/// The subject of the caller that owns a resource.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Owner {
    /// The caller's ISIS subject.
    pub subject: String,
}

/// A verified caller admitted to an operation. The access layers attach it
/// to the request extensions.
#[derive(Clone, Debug)]
pub struct Principal {
    /// The verified ISIS caller, or an anonymous one on an open server.
    pub caller: Caller,
}

impl Principal {
    /// The caller's subject as the owner of what they create.
    pub fn owner(&self) -> Owner {
        Owner {
            subject: self.caller.subject.clone(),
        }
    }
}

impl Access {
    /// The caller `headers` carries, verified against ISIS's keys, with
    /// `peer` checked against the trusted proxies. An open server answers
    /// with an anonymous caller. Fails with [`Refusal::Unauthenticated`] for
    /// a missing or invalid assertion, [`Refusal::UntrustedSource`] for an
    /// untrusted peer, and [`Refusal::KeysUnavailable`] while the keys are
    /// not loaded.
    async fn verify(&self, headers: &HeaderMap, peer: Option<IpAddr>) -> Result<Caller, Refusal> {
        let Mode::Isis { gate, .. } = &*self.mode else {
            return Ok(Caller::new(
                OPEN_SUBJECT,
                SubjectKind::User,
                Credential::Session,
            ));
        };
        gate.verify_from_peer(headers, peer).await.map_err(|error| {
            let refusal = match gate.refusal(&error).status {
                StatusCode::SERVICE_UNAVAILABLE => Refusal::KeysUnavailable,
                StatusCode::FORBIDDEN => Refusal::UntrustedSource,
                _ => Refusal::Unauthenticated,
            };
            tracing::debug!(%error, "ISIS credential refused");
            refusal
        })
    }

    /// Verifies the caller and checks the capability when the operation begins.
    pub async fn admit(
        &self,
        headers: &HeaderMap,
        peer: Option<IpAddr>,
        capability: Capability,
    ) -> Result<Principal, Refusal> {
        let caller = self.verify(headers, peer).await?;
        if matches!(&*self.mode, Mode::Isis { .. })
            && !capability
                .scope_names()
                .any(|scope| caller.has_scope(scope))
        {
            return Err(Refusal::MissingCapability(capability));
        }
        Ok(Principal { caller })
    }
}
