//! Building the ISIS gate and reporting whether its keys are loaded.

use std::{fmt, sync::Arc, time::Duration};

use isis_sdk::{Error, IpPrefix, Issuer, IssuerMetadata, IssuerOptions};

use super::{ticket::Tickets, Access, Mode};

/// The ISIS issuer used when `VOX_ISIS_ISSUER` is not set.
pub const DEFAULT_ISSUER: &str = "https://isis.maix.ovh";

const KEYS_PROBE: Duration = Duration::from_millis(250);

/// How Vox reaches ISIS.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The issuer URL; its keys are at `/.well-known/jwks.json`.
    pub issuer: String,
    /// Which callers the issuer's identities are accepted from.
    pub admission: Admission,
}

/// Which identities and connections a gate accepts.
#[derive(Clone, Debug)]
pub struct Admission {
    /// The public origin Vox is registered under at ISIS, which every
    /// assertion names as its audience.
    pub audience: String,
    /// The networks the proxy in front of Vox connects from; empty accepts
    /// any peer.
    pub trusted_proxies: Vec<IpPrefix>,
    /// The browser origins a signed-in session may send; empty checks none.
    pub session_origins: Vec<String>,
}

/// Which setting [`Access::connect`] refused.
#[derive(Debug)]
pub enum SettingsError {
    /// The issuer is not an absolute `http` or `https` URL, or ISIS refused it.
    Issuer(String),
    /// The audience is not an absolute `http` or `https` origin, or ISIS
    /// refused it.
    Audience(String),
    /// The trusted proxy networks are invalid.
    TrustedProxies(Error),
    /// The session origins are invalid.
    SessionOrigins(Error),
}

impl fmt::Display for SettingsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Issuer(error) => write!(formatter, "Invalid VOX_ISIS_ISSUER: {error}"),
            Self::Audience(error) => write!(formatter, "Invalid VOX_ISIS_AUDIENCE: {error}"),
            Self::TrustedProxies(error) => {
                write!(formatter, "Invalid VOX_ISIS_TRUSTED_PROXIES: {error}")
            }
            Self::SessionOrigins(error) => {
                write!(
                    formatter,
                    "Invalid VOX_CORS_ORIGINS for ISIS sessions: {error}"
                )
            }
        }
    }
}

impl std::error::Error for SettingsError {}

fn require_http_url(value: &str) -> Result<(), String> {
    let rest = value
        .strip_prefix("https://")
        .or_else(|| value.strip_prefix("http://"));
    match rest {
        Some(rest) if !rest.is_empty() && !rest.contains(char::is_whitespace) => Ok(()),
        _ => Err(format!("{value:?} is not an absolute http or https URL")),
    }
}

/// What Vox expects of the issuer at `location`: its name and keys, which do
/// not depend on a trailing slash in the configured URL.
fn issuer_metadata(location: &str) -> IssuerMetadata {
    let issuer = location.trim_end_matches('/');
    IssuerMetadata {
        jwks_uri: format!("{issuer}/.well-known/jwks.json"),
        issuer: issuer.to_owned(),
        ..IssuerMetadata::default()
    }
}

/// Whether ISIS's signing keys are loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keys {
    /// Credentials can be checked, or no credential is required.
    Loaded,
    /// Gated calls answer 503 until the keys load.
    NotLoaded,
}

impl Keys {
    /// What a health body says about the keys; `None` when they are loaded.
    pub fn detail(self) -> Option<&'static str> {
        (self == Self::NotLoaded).then_some("isis keys not loaded")
    }
}

impl Access {
    /// Access for a server on a loopback address with no ISIS: every caller is
    /// admitted as anonymous.
    pub fn open() -> Self {
        Self::new(Mode::Open)
    }

    /// Access that requires an ISIS identity, built without contacting ISIS:
    /// the keys load on first use. Fails naming the setting that is invalid.
    pub fn connect(settings: &Settings) -> Result<Self, SettingsError> {
        require_http_url(&settings.issuer).map_err(SettingsError::Issuer)?;
        require_http_url(&settings.admission.audience).map_err(SettingsError::Audience)?;
        let issuer = Issuer::new(issuer_metadata(&settings.issuer), IssuerOptions::new())
            .map_err(|error| SettingsError::Issuer(error.to_string()))?;
        Self::with_issuer(issuer, &settings.admission)
    }

    /// Access that requires an identity from `issuer` addressed to
    /// `admission.audience`, from peers inside `admission.trusted_proxies`
    /// and, for sessions, from browsers on `admission.session_origins`, when
    /// any are given.
    pub fn with_issuer(issuer: Issuer, admission: &Admission) -> Result<Self, SettingsError> {
        let mut gate = issuer
            .gate(&admission.audience)
            .map_err(|error| SettingsError::Audience(error.to_string()))?;
        if !admission.trusted_proxies.is_empty() {
            gate = gate
                .with_trusted_proxies(admission.trusted_proxies.clone())
                .map_err(SettingsError::TrustedProxies)?;
        }
        if !admission.session_origins.is_empty() {
            gate = gate
                .with_session_origins(admission.session_origins.clone())
                .map_err(SettingsError::SessionOrigins)?;
        }
        Ok(Self::new(Mode::Isis { issuer, gate }))
    }

    fn new(mode: Mode) -> Self {
        Self {
            mode: Arc::new(mode),
            tickets: Tickets::default(),
        }
    }

    /// Whether callers must present an ISIS identity.
    pub(super) fn is_enforced(&self) -> bool {
        matches!(&*self.mode, Mode::Isis { .. })
    }

    /// Whether ISIS's keys are loaded, trying to load them when they are not.
    /// A server that requires no identity always reports them loaded.
    pub async fn keys(&self) -> Keys {
        let Mode::Isis { issuer, .. } = &*self.mode else {
            return Keys::Loaded;
        };
        match tokio::time::timeout(KEYS_PROBE, issuer.ready()).await {
            Ok(Ok(())) => Keys::Loaded,
            _ => Keys::NotLoaded,
        }
    }

    /// Logs whether ISIS's keys can be fetched, once, without waiting for
    /// them: gated calls answer 503 until they load.
    pub async fn announce(&self) {
        let Mode::Isis { issuer, .. } = &*self.mode else {
            tracing::info!("Serving without authentication on a loopback address");
            return;
        };
        match issuer.ready().await {
            Ok(()) => tracing::info!("ISIS keys loaded from {}", issuer.url()),
            Err(error) => tracing::warn!(
                "ISIS keys not loaded from {}: {error}; gated calls answer 503 until they load",
                issuer.url()
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::access::{
        testing::{FakeIsis, AUDIENCE},
        Capability,
    };

    #[tokio::test]
    async fn keys_are_loaded_until_the_issuer_cannot_be_reached() {
        let isis = FakeIsis::new().await;
        assert_eq!(isis.access.keys().await, Keys::Loaded);
        assert_eq!(Access::open().keys().await, Keys::Loaded);
        let unloaded = isis.unloaded();
        assert_eq!(unloaded.keys().await, Keys::NotLoaded);
        assert_eq!(Keys::NotLoaded.detail(), Some("isis keys not loaded"));
        assert_eq!(Keys::Loaded.detail(), None);
    }

    fn settings(issuer: &str, audience: &str) -> Settings {
        Settings {
            issuer: issuer.into(),
            admission: Admission {
                audience: audience.into(),
                trusted_proxies: Vec::new(),
                session_origins: Vec::new(),
            },
        }
    }

    #[test]
    fn a_trailing_slash_on_the_issuer_does_not_change_where_it_is_reached() {
        let plain = issuer_metadata("https://isis.example");
        let slashed = issuer_metadata("https://isis.example/");
        assert_eq!(plain.issuer, slashed.issuer);
        assert_eq!(plain.jwks_uri, "https://isis.example/.well-known/jwks.json");
        assert_eq!(plain.jwks_uri, slashed.jwks_uri);
    }

    #[tokio::test]
    async fn an_assertion_is_accepted_from_an_issuer_configured_with_a_trailing_slash() {
        let isis = FakeIsis::new().await;
        let mut metadata = issuer_metadata(&format!("{}/", isis.issuer.url()));
        metadata.jwks_uri = isis.issuer.metadata().jwks_uri;
        let issuer = Issuer::new(
            metadata,
            IssuerOptions::new().http_client(Arc::new(isis.issuer.clone())),
        )
        .unwrap();
        let admission = Admission {
            audience: AUDIENCE.into(),
            trusted_proxies: Vec::new(),
            session_origins: Vec::new(),
        };
        let access = Access::with_issuer(issuer, &admission).unwrap();
        let caller = FakeIsis::caller("alice", &["vox:speak"], None);
        let (parts, ()) = axum::http::Request::get("/v1/audio/voices")
            .header("x-isis-assertion", isis.assertion(&caller))
            .body(())
            .unwrap()
            .into_parts();
        let principal = access.admit(&parts, None, Capability::Speak).await.unwrap();
        assert_eq!(principal.caller.subject, "alice");
    }

    #[test]
    fn a_refused_setting_is_named() {
        let mut origins = settings("https://isis.example", AUDIENCE);
        origins.admission.session_origins = vec!["*".into()];
        let named = |settings: &Settings| match Access::connect(settings) {
            Err(error) => error.to_string(),
            Ok(_) => String::new(),
        };
        assert!(named(&settings("https://isis.example", "nonsense"))
            .starts_with("Invalid VOX_ISIS_AUDIENCE: "));
        assert!(named(&origins).starts_with("Invalid VOX_CORS_ORIGINS for ISIS sessions: "));
    }
}
