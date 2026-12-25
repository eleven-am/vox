//! Verifying callers and checking their scopes.

use std::{fmt, net::IpAddr, time::SystemTime};

use axum::http::{HeaderMap, StatusCode};
use isis_sdk::{Caller, Credential, SubjectKind};

use super::{deadline::STREAM_CAP, Access, Deadline, Mode, Scope};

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
    /// The caller lacks this scope.
    MissingScope(Scope),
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
            Self::MissingScope(scope) => write!(formatter, "scope {} is required", scope.name()),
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
            Self::UntrustedSource | Self::MissingScope(_) => RefusalKind::Forbidden,
            Self::KeysUnavailable => RefusalKind::Unavailable,
        }
    }
}

/// Whom something belongs to and until when: the subject of the caller that
/// created it and the deadline of that caller's credential.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Owner {
    /// The caller's ISIS subject.
    pub subject: String,
    /// When the work done for the caller must end.
    pub deadline: Deadline,
}

/// A caller admitted to a route or method: who they are and when their
/// streams must end. The access layers add it to the request extensions.
#[derive(Clone, Debug)]
pub struct Principal {
    /// The verified ISIS caller, or an anonymous one on an open server.
    pub caller: Caller,
    /// When this caller's streams must end.
    pub deadline: Deadline,
}

impl Principal {
    /// The caller's subject and deadline, as what they create belongs to.
    pub fn owner(&self) -> Owner {
        Owner {
            subject: self.caller.subject.clone(),
            deadline: self.deadline,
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

    /// Checks that `caller` holds `scope`. An open server grants every scope.
    /// Fails with [`Refusal::MissingScope`] otherwise.
    fn require(&self, caller: &Caller, scope: Scope) -> Result<(), Refusal> {
        match &*self.mode {
            Mode::Open => Ok(()),
            Mode::Isis { .. } if caller.has_scope(scope.name()) => Ok(()),
            Mode::Isis { .. } => Err(Refusal::MissingScope(scope)),
        }
    }

    /// Verifies the caller and requires `scope`, giving the caller the
    /// deadline their streams run under.
    pub async fn admit(
        &self,
        headers: &HeaderMap,
        peer: Option<IpAddr>,
        scope: Scope,
    ) -> Result<Principal, Refusal> {
        let caller = self.verify(headers, peer).await?;
        self.require(&caller, scope)?;
        let deadline = match &*self.mode {
            Mode::Open => Deadline::unbounded(),
            Mode::Isis { .. } => {
                Deadline::of(caller.credential_expires, SystemTime::now(), STREAM_CAP)
            }
        };
        Ok(Principal { caller, deadline })
    }
}
