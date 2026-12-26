//! A fake ISIS for tests: an issuer that mints assertions, and an [`Access`]
//! that trusts it.

use std::{
    sync::Arc,
    time::{Duration, SystemTime},
};

use isis_sdk::{testing::FakeIssuer, Caller, Credential, IpPrefix, IssuerOptions, SubjectKind};

use super::{Access, Admission};

/// The audience the fake gate accepts.
pub(crate) const AUDIENCE: &str = "https://vox.test";

/// A fake ISIS issuer with an access that verifies its assertions.
pub(crate) struct FakeIsis {
    pub(crate) issuer: FakeIssuer,
    pub(crate) access: Access,
}

impl FakeIsis {
    /// A fake ISIS whose gate accepts any peer.
    pub(crate) async fn new() -> Self {
        Self::trusting(Vec::new()).await
    }

    /// A fake ISIS whose gate accepts only peers inside `proxies`.
    pub(crate) async fn trusting(proxies: Vec<IpPrefix>) -> Self {
        let issuer = FakeIssuer::new().unwrap();
        let admission = Self::admission(proxies);
        let access = Access::with_issuer(
            issuer.issuer(IssuerOptions::new()).await.unwrap(),
            &admission,
        )
        .unwrap();
        Self { issuer, access }
    }

    fn admission(proxies: Vec<IpPrefix>) -> Admission {
        Admission {
            audience: AUDIENCE.to_owned(),
            trusted_proxies: proxies,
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
        Access::with_issuer(issuer, &Self::admission(Vec::new())).unwrap()
    }

    /// An access to this issuer whose clock runs `ahead` of the signer's.
    pub(crate) async fn running_ahead(&self, ahead: Duration) -> Access {
        let issuer = self
            .issuer
            .issuer(IssuerOptions::new().clock(Arc::new(move || SystemTime::now() + ahead)))
            .await
            .unwrap();
        Access::with_issuer(issuer, &Self::admission(Vec::new())).unwrap()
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

    /// An assertion for `caller` bound to this method and path.
    pub(crate) fn bound(&self, caller: &Caller, method: &str, path: &str) -> String {
        self.issuer
            .assertion_bound_to(AUDIENCE, caller, method, &format!("{AUDIENCE}{path}"))
            .unwrap()
    }

    /// Signed fixtures with each required binding claim omitted or empty.
    pub(crate) fn incomplete_bindings(
        &self,
        method: &str,
        path: &str,
    ) -> impl Iterator<Item = (Vec<&'static str>, String)> + '_ {
        let cases = [
            (vec!["jti"], false),
            (vec!["jti"], true),
            (vec!["htm"], false),
            (vec!["htu"], false),
            (vec!["htm", "htu"], false),
        ];
        let target = format!("{AUDIENCE}{path}");
        let method = method.to_owned();
        cases.into_iter().map(move |(fields, empty)| {
            use serde_json::json;

            let mut claims = self
                .issuer
                .standard_claims(AUDIENCE, Duration::from_secs(60));
            claims.extend([
                ("sub".into(), json!("alice")),
                ("credential".into(), json!("user_key")),
                ("subject_type".into(), json!("user")),
                ("scope".into(), json!("vox:speak")),
                ("htm".into(), json!(method)),
                ("htu".into(), json!(target)),
            ]);
            for field in &fields {
                if empty {
                    claims.insert((*field).into(), json!(""));
                } else {
                    claims.remove(*field);
                }
            }
            let assertion = self
                .issuer
                .sign(isis_sdk::testing::TYPE_ASSERTION, claims)
                .unwrap();
            (fields, assertion)
        })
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
