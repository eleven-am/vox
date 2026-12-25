//! A fake ISIS for tests: an issuer that mints assertions, and an [`Access`]
//! that trusts it.

use std::{
    collections::BTreeSet,
    sync::LazyLock,
    time::{Duration, SystemTime},
};

use axum::Router;
use isis_sdk::{testing::FakeIssuer, Caller, Credential, IpPrefix, IssuerOptions, SubjectKind};

use regex::Regex;

use super::Access;

static ROUTE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"RouteId\((\d+)\): MethodRouter\(MethodRouter \{ (.*?) allow_header"#).unwrap()
});
static HANDLER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(get|delete|patch|post|put): (?:BoxedHandler|Route)").unwrap());
static PATH: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"RouteId\((\d+)\): "(/[^"]*)""#).unwrap());

/// The method and path of every handler registered on `router`, read from
/// its `Debug` output, which axum 0.8.9 (pinned) prints in full.
pub(crate) fn declared_routes<S>(router: &Router<S>) -> BTreeSet<(String, String)> {
    let debug = format!("{router:?}");
    let section = debug
        .split_once("fallback_router")
        .map_or(debug.as_str(), |(routes, _)| routes);
    let (routes, paths) = section
        .split_once("node: Node")
        .expect("the router prints its path node");
    let mut declared = BTreeSet::new();
    for route in ROUTE.captures_iter(routes) {
        let path = PATH
            .captures_iter(paths)
            .find(|path| path[1] == route[1])
            .expect("every route has a path");
        for handler in HANDLER.captures_iter(&route[2]) {
            declared.insert((handler[1].to_uppercase(), path[2].to_owned()));
        }
    }
    assert!(!declared.is_empty(), "no routes were read from {debug}");
    declared
}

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

    /// An access to this issuer whose keys were never fetched and now cannot
    /// be, so no credential can be checked.
    pub(crate) fn unloaded(&self) -> Access {
        self.issuer.set_available(false);
        let issuer = isis_sdk::Issuer::new(
            self.issuer.metadata(),
            IssuerOptions::new().http_client(std::sync::Arc::new(self.issuer.clone())),
        )
        .unwrap();
        Access::new(issuer, AUDIENCE, Vec::new()).unwrap()
    }

    /// A fake ISIS whose gate accepts only peers inside `proxies`.
    pub(crate) async fn trusting(proxies: Vec<IpPrefix>) -> Self {
        let issuer = FakeIssuer::new().unwrap();
        let access = Access::new(
            issuer.issuer(IssuerOptions::new()).await.unwrap(),
            AUDIENCE,
            proxies,
        )
        .unwrap();
        Self { issuer, access }
    }

    /// A caller `subject` holding `scopes`, whose credential expires at
    /// `expires` when given.
    pub(crate) fn caller(subject: &str, scopes: &[&str], expires: Option<Duration>) -> Caller {
        let mut caller = Caller::new(subject, SubjectKind::User, Credential::UserKey);
        caller.scopes = scopes.iter().map(|scope| (*scope).to_owned()).collect();
        caller.credential_expires = expires.map(|after| SystemTime::now() + after);
        caller
    }

    /// The signed assertion ISIS would forward for `caller`.
    pub(crate) fn assertion(&self, caller: &Caller) -> String {
        self.issuer.assertion_for(AUDIENCE, caller).unwrap()
    }
}
