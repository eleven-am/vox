//! A fake ISIS for tests: an issuer that mints assertions, and an [`Access`]
//! that trusts it.

use std::{
    sync::Arc,
    time::{Duration, SystemTime},
};

use isis_sdk::{
    testing::{FakeIssuer, TYPE_ASSERTION},
    Caller, Credential, IpPrefix, IssuerOptions, SubjectKind,
};
use serde_json::{json, Map, Value};

use super::{Access, Admission};

mod assertion_claims;

use assertion_claims::bound_claims;

/// The audience the fake gate accepts.
pub(crate) const AUDIENCE: &str = "https://vox.test";

/// Lifetime of assertions minted by `FakeIssuer::assertion_bound_to`.
const SDK_ASSERTION_LIFETIME: Duration = Duration::from_secs(60);

enum Defect {
    Missing,
    Empty,
}

/// A fake ISIS issuer with an access that verifies its assertions.
pub(crate) struct FakeIsis {
    pub(crate) issuer: FakeIssuer,
    pub(crate) access: Access,
}

impl FakeIsis {
    /// A fake ISIS whose gate accepts any peer.
    pub(crate) async fn new() -> Self {
        Self::with_options(IssuerOptions::new()).await
    }

    /// A fake ISIS with custom SDK options and a gate that accepts any peer.
    pub(crate) async fn with_options(options: IssuerOptions) -> Self {
        Self::configured(Vec::new(), options).await
    }

    /// A fake ISIS whose gate accepts only peers inside `proxies`.
    pub(crate) async fn trusting(proxies: Vec<IpPrefix>) -> Self {
        Self::configured(proxies, IssuerOptions::new()).await
    }

    async fn configured(proxies: Vec<IpPrefix>, options: IssuerOptions) -> Self {
        let issuer = FakeIssuer::new().unwrap();
        let access = Access::with_issuer(
            issuer.issuer(options).await.unwrap(),
            &Self::admission(proxies),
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
        Self::access_for(issuer)
    }

    /// An access whose clock is past the fixture assertion's lifetime and leeway.
    pub(crate) async fn after_assertion_expiry(&self) -> Access {
        let clock = Arc::new(|| SystemTime::now() + SDK_ASSERTION_LIFETIME * 2);
        let issuer = self
            .issuer
            .issuer(IssuerOptions::new().clock(clock))
            .await
            .unwrap();
        Self::access_for(issuer)
    }

    /// An access for this fixture's audience using a configured issuer.
    pub(crate) fn access_for(issuer: isis_sdk::Issuer) -> Access {
        Access::with_issuer(issuer, &Self::admission(Vec::new())).unwrap()
    }

    /// A caller `subject` holding `scopes`, whose credential expires after
    /// `expires` when given.
    pub(crate) fn caller(subject: &str, scopes: &[&str], expires: Option<Duration>) -> Caller {
        Self::caller_with(
            SubjectKind::User,
            Credential::UserKey,
            subject,
            scopes,
            expires,
        )
    }

    /// A signed-in browser session of `subject` holding `scopes`.
    pub(crate) fn session(subject: &str, scopes: &[&str]) -> Caller {
        Self::caller_with(
            SubjectKind::User,
            Credential::Session,
            subject,
            scopes,
            None,
        )
    }

    /// An OAuth service caller `subject` holding `scopes`.
    pub(crate) fn service_caller(subject: &str, scopes: &[&str]) -> Caller {
        Self::caller_with(
            SubjectKind::Service,
            Credential::Oauth,
            subject,
            scopes,
            None,
        )
    }

    fn caller_with(
        kind: SubjectKind,
        credential: Credential,
        subject: &str,
        scopes: &[&str],
        expires: Option<Duration>,
    ) -> Caller {
        let mut caller = Caller::new(subject, kind, credential);
        caller.scopes = scopes.iter().map(|scope| (*scope).to_owned()).collect();
        caller.credential_expires = expires.map(|after| SystemTime::now() + after);
        caller
    }

    /// A signed service access token in an Authorization header.
    pub(crate) fn bearer(&self, scopes: &[&str]) -> String {
        self.access_header(&Self::service_caller("direct", scopes))
    }

    /// A signed access token explicitly identifying an interactive session.
    pub(crate) fn session_bearer(&self, scopes: &[&str]) -> String {
        self.access_header(&Self::session("interactive", scopes))
    }

    fn access_header(&self, caller: &Caller) -> String {
        let token = self
            .issuer
            .access_token_for(AUDIENCE, caller, None)
            .unwrap();
        format!("Bearer {token}")
    }

    /// An assertion for `caller` bound to this method and path.
    pub(crate) fn bound(&self, caller: &Caller, method: &str, path: &str) -> String {
        self.issuer
            .assertion_bound_to(AUDIENCE, caller, method, &format!("{AUDIENCE}{path}"))
            .unwrap()
    }

    /// An intact service assertion and fresh assertions with defects in the same bindings.
    pub(crate) fn binding_assertions(
        &self,
        method: &str,
        path: &str,
    ) -> (
        String,
        impl Iterator<Item = (&'static [&'static str], String)> + '_,
    ) {
        let cases = [
            (&["jti"][..], Defect::Missing),
            (&["jti"][..], Defect::Empty),
            (&["htm"][..], Defect::Missing),
            (&["htu"][..], Defect::Missing),
            (&["htm", "htu"][..], Defect::Missing),
        ];
        let caller = Self::service_caller("readable", &["vox:speak"]);
        let method = method.to_owned();
        let url = format!("{AUDIENCE}{path}");
        let claims = move || {
            bound_claims(
                &self.issuer,
                AUDIENCE,
                &caller,
                &method,
                &url,
                SDK_ASSERTION_LIFETIME,
            )
        };
        let control = self.issuer.sign(TYPE_ASSERTION, claims()).unwrap();
        let defective = cases.into_iter().map(move |(fields, defect)| {
            let mut claims = claims();
            apply_defect(&mut claims, fields, defect);
            let assertion = self.issuer.sign(TYPE_ASSERTION, claims).unwrap();
            (fields, assertion)
        });
        (control, defective)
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

fn apply_defect(claims: &mut Map<String, Value>, fields: &[&str], defect: Defect) {
    for &field in fields {
        match defect {
            Defect::Missing => {
                claims.remove(field);
            }
            Defect::Empty => {
                claims.insert(field.into(), json!(""));
            }
        }
    }
}
