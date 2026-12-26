//! Verifying callers and checking their scopes.

use std::{convert::Infallible, fmt};

use axum::http::{Request, Response, StatusCode};
use isis_sdk::{tower::PeerExtractor, Caller, Credential, SubjectKind};
use tower::{service_fn, Layer, ServiceExt};

use super::{Access, Capability, Mode};

/// The subject of every caller of a server running without ISIS.
const OPEN_SUBJECT: &str = "anonymous";

/// Why a request was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The credential is missing, expired or invalid.
    Unauthenticated,
    /// The connection did not come from a trusted proxy.
    UntrustedSource,
    /// The caller lacks a scope that grants this capability.
    MissingCapability(Capability),
    /// ISIS signing keys or replay protection are unavailable.
    Unavailable,
}

impl fmt::Display for Refusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unauthenticated => formatter.write_str("missing or invalid ISIS credential"),
            Self::UntrustedSource => {
                formatter.write_str("request did not come from a trusted proxy")
            }
            Self::MissingCapability(capability) => {
                write!(formatter, "{} is required", capability.requirement())
            }
            Self::Unavailable => formatter.write_str("ISIS verification is unavailable"),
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
            Self::Unavailable => RefusalKind::Unavailable,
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

#[derive(Debug)]
struct AdmissionResponse<B>(Option<Request<B>>);

impl<B> From<String> for AdmissionResponse<B> {
    fn from(_: String) -> Self {
        Self(None)
    }
}

impl Access {
    /// Verifies and attaches the caller, then checks the operation's capability.
    ///
    /// Fails with [`Refusal::Unauthenticated`] for a missing or invalid
    /// assertion or an unsupported credential, [`Refusal::UntrustedSource`]
    /// for an untrusted peer, [`Refusal::Unavailable`] if verification is
    /// unavailable, or [`Refusal::MissingCapability`] if the caller lacks the
    /// operation's capability.
    pub async fn admit<B: Send + 'static>(
        &self,
        mut request: Request<B>,
        peer_of: PeerExtractor,
        capability: Capability,
    ) -> Result<Request<B>, Refusal> {
        let caller = match &*self.mode {
            Mode::Open => Caller::new(OPEN_SUBJECT, SubjectKind::User, Credential::Session),
            Mode::Isis { gate, .. } => {
                let verify =
                    gate.clone()
                        .with_peer_extractor(peer_of)
                        .layer(service_fn(|request| async {
                            Ok::<_, Infallible>(Response::new(AdmissionResponse(Some(request))))
                        }));
                let response = verify
                    .oneshot(request)
                    .await
                    .unwrap_or_else(|never| match never {});
                let (parts, AdmissionResponse(verified)) = response.into_parts();
                request = verified.ok_or_else(|| {
                    tracing::debug!(status = %parts.status, "ISIS gate refused request");
                    match parts.status {
                        StatusCode::SERVICE_UNAVAILABLE => Refusal::Unavailable,
                        StatusCode::FORBIDDEN => Refusal::UntrustedSource,
                        _ => Refusal::Unauthenticated,
                    }
                })?;
                let caller = request
                    .extensions_mut()
                    .remove::<Caller>()
                    .ok_or(Refusal::Unauthenticated)?;
                require_service_credential(&caller)?;
                if !capability.granted_by(&caller) {
                    return Err(Refusal::MissingCapability(capability));
                }
                caller
            }
        };
        request.extensions_mut().insert(Principal { caller });
        Ok(request)
    }
}

fn require_service_credential(caller: &Caller) -> Result<(), Refusal> {
    if !matches!(caller.credential, Credential::UserKey | Credential::Oauth) {
        tracing::debug!("ISIS credential type is not accepted");
        return Err(Refusal::Unauthenticated);
    }
    let claims = caller.raw_claims();
    if ["jti", "htm", "htu"].iter().any(|name| {
        !claims
            .get(*name)
            .and_then(serde_json::Value::as_str)
            .is_some_and(|value| !value.trim().is_empty())
    }) {
        tracing::debug!("ISIS assertion lacks a replay ID or request binding");
        return Err(Refusal::Unauthenticated);
    }
    Ok(())
}
