//! Configuring and building ISIS verifiers.

use std::{fmt, sync::Arc};

use axum::http::Uri;
use isis_sdk::{
    canonical_origin, tower::GateLayer, Error, IpPrefix, Issuer, IssuerMetadata, IssuerOptions,
    ResourceConfig,
};

use super::{Access, Mode};

/// The ISIS issuer used when `VOX_ISIS_ISSUER` is not set.
pub const DEFAULT_ISSUER: &str = "https://isis.maix.ovh";

/// How Vox reaches ISIS.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The HTTPS issuer whose keys are at `/.well-known/jwks.json`.
    pub issuer: String,
    /// Which callers the issuer's identities are accepted from.
    pub admission: Admission,
}

/// Which identities and connections a gate accepts.
#[derive(Clone, Debug)]
pub struct Admission {
    /// The public origin Vox is registered under at ISIS, which every
    /// assertion and direct access token must name as audience.
    pub audience: String,
    /// Allowed assertion peers. Empty trusts any peer. Direct Bearer
    /// authentication is independent of these networks.
    pub trusted_proxies: Vec<IpPrefix>,
}

/// Which setting [`Access::connect`] refused.
#[derive(Debug)]
pub enum SettingsError {
    /// The issuer is not an absolute HTTPS URL, or the SDK refused it.
    Issuer(String),
    /// The audience is not an absolute `http` or `https` origin, or ISIS
    /// refused it.
    Audience(String),
    /// The trusted proxy networks are invalid.
    TrustedProxies(Error),
}

impl fmt::Display for SettingsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Issuer(error) => write!(formatter, "Invalid VOX_ISIS_ISSUER: {error}"),
            Self::Audience(error) => write!(formatter, "Invalid VOX_ISIS_AUDIENCE: {error}"),
            Self::TrustedProxies(error) => {
                write!(formatter, "Invalid VOX_ISIS_TRUSTED_PROXIES: {error}")
            }
        }
    }
}

impl std::error::Error for SettingsError {}

/// Validates the issuer URL and removes its trailing slash.
fn issuer_url(value: &str) -> Result<&str, SettingsError> {
    let valid = value.parse::<Uri>().is_ok_and(|uri| {
        uri.scheme_str() == Some("https")
            && uri.host().is_some_and(|host| !host.is_empty())
            && uri
                .authority()
                .is_some_and(|authority| !authority.as_str().contains('@'))
            && uri.query().is_none()
            && !value.contains('#')
    });
    if !valid {
        return Err(SettingsError::Issuer(
            "expected an absolute HTTPS issuer URL without credentials, query, or fragment".into(),
        ));
    }
    Ok(value.trim_end_matches('/'))
}

fn issuer_metadata(location: &str) -> Result<IssuerMetadata, SettingsError> {
    let issuer = issuer_url(location)?;
    Ok(IssuerMetadata {
        jwks_uri: format!("{issuer}/.well-known/jwks.json"),
        issuer: issuer.to_owned(),
        ..IssuerMetadata::default()
    })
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
        let issuer = Issuer::new(issuer_metadata(&settings.issuer)?, IssuerOptions::new())
            .map_err(|error| SettingsError::Issuer(error.to_string()))?;
        Self::with_issuer(issuer, &settings.admission)
    }

    /// Access that requires an identity from `issuer` addressed to
    /// `admission.audience`, with proxy restrictions on assertions only.
    pub fn with_issuer(issuer: Issuer, admission: &Admission) -> Result<Self, SettingsError> {
        let audience = &admission.audience;
        let is_http_origin = audience.parse::<Uri>().is_ok_and(|uri| {
            matches!(uri.scheme_str(), Some("http" | "https"))
                && uri.host().is_some_and(|host| !host.is_empty())
        });
        if !is_http_origin
            || audience.contains(['@', '?', '#'])
            || canonical_origin(audience) != *audience
        {
            return Err(SettingsError::Audience(
                "expected the public origin exactly as registered".into(),
            ));
        }
        let resource = issuer
            .resource(ResourceConfig::new(audience).audience(audience))
            .map_err(|error| SettingsError::Audience(error.to_string()))?;
        let mut gate = issuer
            .gate(audience)
            .map_err(|error| SettingsError::Audience(error.to_string()))?;
        if !admission.trusted_proxies.is_empty() {
            gate = gate
                .with_trusted_proxies(admission.trusted_proxies.clone())
                .map_err(SettingsError::TrustedProxies)?;
        }
        Ok(Self::new(Mode::Isis {
            issuer,
            gate: GateLayer::new(gate),
            resource: Box::new(resource),
            audience: audience.clone(),
        }))
    }

    fn new(mode: Mode) -> Self {
        Self {
            mode: Arc::new(mode),
        }
    }

    /// Whether callers must present an ISIS identity.
    pub(super) fn is_enforced(&self) -> bool {
        matches!(&*self.mode, Mode::Isis { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::access::{
        testing::{FakeIsis, AUDIENCE},
        Capability, Principal,
    };

    fn settings(issuer: &str, audience: &str) -> Settings {
        Settings {
            issuer: issuer.into(),
            admission: Admission {
                audience: audience.into(),
                trusted_proxies: Vec::new(),
            },
        }
    }

    #[test]
    fn a_trailing_slash_on_the_issuer_does_not_change_where_it_is_reached() {
        let plain = issuer_metadata("https://isis.example").unwrap();
        let slashed = issuer_metadata("https://isis.example/").unwrap();
        assert_eq!(plain.issuer, slashed.issuer);
        assert_eq!(plain.jwks_uri, "https://isis.example/.well-known/jwks.json");
        assert_eq!(plain.jwks_uri, slashed.jwks_uri);
    }

    #[tokio::test]
    async fn an_assertion_is_accepted_from_an_issuer_configured_with_a_trailing_slash() {
        let isis = FakeIsis::new().await;
        let mut metadata = issuer_metadata(&format!("{}/", isis.issuer.url())).unwrap();
        metadata.jwks_uri = isis.issuer.metadata().jwks_uri;
        let issuer = Issuer::new(
            metadata,
            IssuerOptions::new().http_client(Arc::new(isis.issuer.clone())),
        )
        .unwrap();
        let access = FakeIsis::access_for(issuer);
        let caller = FakeIsis::caller("alice", &["vox:speak"], None);
        let path = "/v1/audio/voices";
        let request = axum::http::Request::get(path)
            .header("x-isis-assertion", isis.bound(&caller, "GET", path))
            .body(())
            .unwrap();
        let admitted = access
            .admit(request, |_| None, Capability::Speak)
            .await
            .unwrap();
        assert_eq!(
            admitted
                .extensions()
                .get::<Principal>()
                .unwrap()
                .caller
                .subject,
            "alice"
        );
    }

    #[test]
    fn the_issuer_must_be_an_absolute_https_url_without_credentials_or_query() {
        for issuer in [
            "http://isis.example",
            "https:///issuer",
            "https://isis.example?tenant=test",
            "https://isis.example#issuer",
            "https://name@isis.example",
        ] {
            let error = Access::connect(&settings(issuer, AUDIENCE)).err().unwrap();
            assert_eq!(
                error.to_string(),
                "Invalid VOX_ISIS_ISSUER: expected an absolute HTTPS issuer URL without credentials, query, or fragment"
            );
        }
    }

    #[test]
    fn a_refused_setting_is_named() {
        let named = |settings: &Settings| match Access::connect(settings) {
            Err(error) => error.to_string(),
            Ok(_) => String::new(),
        };
        assert!(named(&settings("https://isis.example", "nonsense"))
            .starts_with("Invalid VOX_ISIS_AUDIENCE: "));
        for audience in [
            "https://vox.example/v1",
            "https://vox.example/",
            "https://vox.example?query",
            "https://user@vox.example",
        ] {
            assert!(named(&settings("https://isis.example", audience))
                .starts_with("Invalid VOX_ISIS_AUDIENCE: "));
        }
    }
}
