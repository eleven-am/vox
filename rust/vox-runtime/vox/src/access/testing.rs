//! A fake ISIS for tests: an issuer that mints assertions, and an [`Access`]
//! that trusts it.

use std::{
    sync::Arc,
    time::{Duration, SystemTime},
};

use isis_sdk::{testing::FakeIssuer, Caller, Credential, IpPrefix, IssuerOptions, SubjectKind};

use super::{Access, Settings};

/// The audience the fake gate accepts.
pub(crate) const AUDIENCE: &str = "https://vox.test";

/// A fake ISIS issuer with an access that verifies its assertions.
pub(crate) struct FakeIsis {
    pub(crate) issuer: FakeIssuer,
    pub(crate) access: Access,
}

impl FakeIsis {
    /// A fake ISIS whose gate accepts any peer and any origin.
    pub(crate) async fn new() -> Self {
        Self::configured(Vec::new(), Vec::new()).await
    }

    /// A fake ISIS whose gate accepts only peers inside `proxies`.
    pub(crate) async fn trusting(proxies: Vec<IpPrefix>) -> Self {
        Self::configured(proxies, Vec::new()).await
    }

    /// A fake ISIS whose gate accepts signed-in sessions only from `origins`.
    pub(crate) async fn allowing_origins(origins: &[&str]) -> Self {
        let origins = origins.iter().map(|origin| (*origin).to_owned()).collect();
        Self::configured(Vec::new(), origins).await
    }

    async fn configured(proxies: Vec<IpPrefix>, origins: Vec<String>) -> Self {
        let issuer = FakeIssuer::new().unwrap();
        let settings = Self::settings(&issuer, proxies, origins);
        let access = Access::with_issuer(
            issuer.issuer(IssuerOptions::new()).await.unwrap(),
            &settings,
        )
        .unwrap();
        Self { issuer, access }
    }

    fn settings(issuer: &FakeIssuer, proxies: Vec<IpPrefix>, origins: Vec<String>) -> Settings {
        Settings {
            issuer: issuer.url().to_owned(),
            audience: AUDIENCE.to_owned(),
            trusted_proxies: proxies,
            session_origins: origins,
        }
    }

    /// An access to this issuer whose keys were never fetched and now cannot
    /// be, so no credential can be checked.
    pub(crate) fn unloaded(&self) -> Access {
        self.issuer.set_available(false);
        let issuer = isis_sdk::Issuer::new(
            self.issuer.metadata(),
            IssuerOptions::new().http_client(Arc::new(self.issuer.clone())),
        )
        .unwrap();
        Access::with_issuer(
            issuer,
            &Self::settings(&self.issuer, Vec::new(), Vec::new()),
        )
        .unwrap()
    }

    /// An access to this issuer whose clock runs `ahead` of the signer's.
    pub(crate) async fn running_ahead(&self, ahead: Duration) -> Access {
        let issuer = self
            .issuer
            .issuer(IssuerOptions::new().clock(Arc::new(move || SystemTime::now() + ahead)))
            .await
            .unwrap();
        Access::with_issuer(
            issuer,
            &Self::settings(&self.issuer, Vec::new(), Vec::new()),
        )
        .unwrap()
    }

    /// A caller `subject` holding `scopes`, whose credential expires after
    /// `expires` when given.
    pub(crate) fn caller(subject: &str, scopes: &[&str], expires: Option<Duration>) -> Caller {
        Self::caller_with(Credential::UserKey, subject, scopes, expires)
    }

    /// A signed-in browser session of `subject` holding `scopes`.
    pub(crate) fn session(subject: &str, scopes: &[&str]) -> Caller {
        Self::caller_with(Credential::Session, subject, scopes, None)
    }

    fn caller_with(
        credential: Credential,
        subject: &str,
        scopes: &[&str],
        expires: Option<Duration>,
    ) -> Caller {
        let mut caller = Caller::new(subject, SubjectKind::User, credential);
        caller.scopes = scopes.iter().map(|scope| (*scope).to_owned()).collect();
        caller.credential_expires = expires.map(|after| SystemTime::now() + after);
        caller
    }

    /// The signed assertion ISIS would forward for `caller`.
    pub(crate) fn assertion(&self, caller: &Caller) -> String {
        self.issuer.assertion_for(AUDIENCE, caller).unwrap()
    }

    /// An assertion for `caller` addressed to a different audience.
    pub(crate) fn assertion_for_another_audience(&self, caller: &Caller) -> String {
        self.issuer
            .assertion_for("https://elsewhere.test", caller)
            .unwrap()
    }

    /// An assertion for `caller` signed by a key this ISIS does not publish.
    pub(crate) fn assertion_from_another_key(caller: &Caller) -> String {
        FakeIssuer::new()
            .unwrap()
            .assertion_for(AUDIENCE, caller)
            .unwrap()
    }
}
