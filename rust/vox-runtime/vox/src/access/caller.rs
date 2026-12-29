//! Verifying callers and checking their scopes.

use std::{convert::Infallible, fmt};

use axum::http::{header::AUTHORIZATION, Request, Response, StatusCode};
use isis_sdk::{
    tower::{GateLayer, PeerExtractor},
    Caller, Credential, Resource, SubjectKind,
};
use tower::{service_fn, Layer, ServiceExt};

use super::{Access, Capability, Mode};

/// The subject of every caller of a server running without ISIS.
const OPEN_SUBJECT: &str = "anonymous";

/// Why a request was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The credential is missing, expired or invalid.
    Unauthenticated,
    /// An assertion arrived from a peer outside the trusted proxies.
    UntrustedSource,
    /// An interactive ISIS session is not permitted to call Vox.
    InteractiveSession,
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
            Self::InteractiveSession => {
                formatter.write_str("interactive ISIS sessions are not accepted")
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
            Self::UntrustedSource | Self::InteractiveSession | Self::MissingCapability(_) => {
                RefusalKind::Forbidden
            }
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

/// Adapts the gate response to carry the verified request or a refusal status.
struct AdmissionResponse<B>(Option<Request<B>>);

impl<B> From<String> for AdmissionResponse<B> {
    fn from(_: String) -> Self {
        Self(None)
    }
}

/// Must match the private assertion header of the ISIS SDK gate profile.
const ASSERTION: &str = "x-isis-assertion";

/// Require exactly one Bearer header before SDK verification. The resource
/// role also accepts DPoP and otherwise reads only the first header.
async fn verify_bearer<B>(
    resource: &Resource,
    request: Request<B>,
) -> Result<(Request<B>, Caller), Refusal> {
    let (parts, body) = request.into_parts();
    let mut values = parts.headers.get_all(AUTHORIZATION).iter();
    let scheme = values
        .next()
        .and_then(|value| value.to_str().ok())
        .and_then(|line| line.trim().split_once(' '))
        .map(|(scheme, _)| scheme);
    if values.next().is_some() || !scheme.is_some_and(|s| s.eq_ignore_ascii_case("Bearer")) {
        tracing::info!("Missing or ambiguous ISIS Bearer credential");
        return Err(Refusal::Unauthenticated);
    }
    let caller = resource.verify(&parts).await.map_err(|error| {
        let status = resource.refusal(&error, &parts).status;
        tracing::info!(%status, "ISIS resource refused request");
        refusal_for(status)
    })?;
    Ok((Request::from_parts(parts, body), caller))
}

async fn verify_assertion<B: Send + 'static>(
    gate: &GateLayer,
    request: Request<B>,
    peer_of: PeerExtractor,
) -> Result<(Request<B>, Caller), Refusal> {
    let service = gate
        .clone()
        .with_peer_extractor(peer_of)
        .layer(service_fn(|request| async {
            Ok::<_, Infallible>(Response::new(AdmissionResponse(Some(request))))
        }));
    let response = service
        .oneshot(request)
        .await
        .unwrap_or_else(|never| match never {});
    let (parts, AdmissionResponse(verified)) = response.into_parts();
    let mut request = verified.ok_or_else(|| {
        tracing::info!(status = %parts.status, "ISIS gate refused request");
        refusal_for(parts.status)
    })?;
    let caller = request
        .extensions_mut()
        .remove::<Caller>()
        .ok_or(Refusal::Unauthenticated)?;
    Ok((request, caller))
}

fn refusal_for(status: StatusCode) -> Refusal {
    match status {
        StatusCode::SERVICE_UNAVAILABLE => Refusal::Unavailable,
        StatusCode::FORBIDDEN => Refusal::UntrustedSource,
        _ => Refusal::Unauthenticated,
    }
}

impl Access {
    /// Verifies and attaches the caller, then checks the operation's capability.
    ///
    /// An assertion always selects the gateway, even when invalid. Only
    /// requests without one can authenticate directly with a Bearer token.
    ///
    /// Fails with [`Refusal::Unauthenticated`] for a missing or invalid
    /// credential, [`Refusal::UntrustedSource`] for an untrusted peer,
    /// [`Refusal::InteractiveSession`] for an interactive session,
    /// [`Refusal::Unavailable`] if verification is unavailable, or
    /// [`Refusal::MissingCapability`] if the caller lacks the operation's capability.
    pub async fn admit<B: Send + 'static>(
        &self,
        request: Request<B>,
        peer_of: PeerExtractor,
        capability: Capability,
    ) -> Result<Request<B>, Refusal> {
        let (mut request, caller) = match &*self.mode {
            Mode::Open => (
                request,
                Caller::new(OPEN_SUBJECT, SubjectKind::User, Credential::Session),
            ),
            Mode::Isis { gate, .. } if request.headers().contains_key(ASSERTION) => {
                verify_assertion(gate, request, peer_of).await?
            }
            Mode::Isis { resource, .. } => verify_bearer(resource, request).await?,
        };
        let enforced = self.is_enforced();
        if enforced && !matches!(caller.credential, Credential::UserKey | Credential::Oauth) {
            tracing::info!("ISIS caller used an interactive session");
            return Err(Refusal::InteractiveSession);
        }
        if enforced && !capability.granted_by(&caller) {
            tracing::info!(?capability, "ISIS caller lacks the operation capability");
            return Err(Refusal::MissingCapability(capability));
        }
        request.extensions_mut().insert(Principal { caller });
        Ok(request)
    }
}
