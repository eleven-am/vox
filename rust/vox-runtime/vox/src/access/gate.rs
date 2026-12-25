//! Building the ISIS gate and reporting whether its keys are loaded.

use std::{sync::Arc, time::Duration};

use isis_sdk::{Error, IpPrefix, Issuer, IssuerMetadata, IssuerOptions};

use super::{
    ticket::{Tickets, TICKET_TTL},
    Access, Mode, Owner, Ticket, TicketsFull,
};

/// The ISIS issuer used when `VOX_ISIS_ISSUER` is not set.
pub const DEFAULT_ISSUER: &str = "https://isis.maix.ovh";

const KEYS_PROBE: Duration = Duration::from_millis(250);

/// How Vox reaches ISIS.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The issuer URL; its keys are at `/.well-known/jwks.json`.
    pub issuer: String,
    /// The public origin Vox is registered under at ISIS, which every
    /// assertion names as its audience.
    pub audience: String,
    /// The networks the proxy in front of Vox connects from; empty accepts
    /// any peer.
    pub trusted_proxies: Vec<IpPrefix>,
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
        Self::with_mode(Mode::Open)
    }

    /// Access that requires an ISIS identity, built without contacting ISIS:
    /// the keys load on first use. Fails when the settings are invalid.
    pub fn connect(settings: Settings) -> Result<Self, Error> {
        let issuer = Issuer::new(
            IssuerMetadata {
                jwks_uri: format!(
                    "{}/.well-known/jwks.json",
                    settings.issuer.trim_end_matches('/')
                ),
                issuer: settings.issuer,
                ..IssuerMetadata::default()
            },
            IssuerOptions::new(),
        )?;
        Self::new(issuer, &settings.audience, settings.trusted_proxies)
    }

    /// Access that requires an identity from `issuer` addressed to
    /// `audience`, from peers inside `trusted_proxies` when any are given.
    pub fn new(
        issuer: Issuer,
        audience: &str,
        trusted_proxies: Vec<IpPrefix>,
    ) -> Result<Self, Error> {
        let mut gate = issuer.gate(audience)?;
        if !trusted_proxies.is_empty() {
            gate = gate.with_trusted_proxies(trusted_proxies)?;
        }
        Ok(Self::with_mode(Mode::Isis { issuer, gate }))
    }

    fn with_mode(mode: Mode) -> Self {
        Self {
            mode: Arc::new(mode),
            tickets: Tickets::new(TICKET_TTL),
        }
    }

    /// Whether callers must present an ISIS identity.
    pub fn is_enforced(&self) -> bool {
        matches!(&*self.mode, Mode::Isis { .. })
    }

    /// Checks that saved voices have the identity they require: they are
    /// never served to callers who are not checked. `vox serve` calls this
    /// while reading its configuration, and the HTTP router calls it again
    /// for library callers.
    pub fn check_voice_storage(&self) -> Result<(), &'static str> {
        if self.is_enforced() {
            Ok(())
        } else {
            Err("Voice storage requires ISIS (VOX_ISIS_AUDIENCE)")
        }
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

    /// Issues a socket ticket that opens the RTC socket for `owner`.
    pub fn issue_ticket(&self, owner: Owner) -> Result<Ticket, TicketsFull> {
        self.tickets.issue(owner)
    }

    /// Spends a socket ticket, returning whom it was issued to.
    pub fn redeem_ticket(&self, value: &str) -> Option<Owner> {
        self.tickets.redeem(value)
    }
}
