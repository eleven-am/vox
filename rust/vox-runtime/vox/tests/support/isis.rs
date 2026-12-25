//! A fake ISIS in front of a running Vox, shared by the acceptance tests:
//! it mints the assertions the proxy would forward and verifies them through
//! the server's own access.

use std::{
    sync::OnceLock,
    time::{Duration, SystemTime},
};

use isis_sdk::{testing::FakeIssuer, Caller, Credential, IssuerOptions, SubjectKind};
use vox::access::{Access, Scope, Settings};

const AUDIENCE: &str = "https://vox.test";

struct Isis {
    issuer: FakeIssuer,
    access: Access,
}

static ISIS: OnceLock<Isis> = OnceLock::new();

fn installed() -> &'static Isis {
    ISIS.get().expect("install the fake ISIS first")
}

/// Starts the fake ISIS the acceptance run authenticates against; later
/// calls keep the one already running.
pub(crate) async fn install() {
    if ISIS.get().is_some() {
        return;
    }
    let issuer = FakeIssuer::new().unwrap();
    let settings = Settings {
        issuer: issuer.url().to_owned(),
        audience: AUDIENCE.to_owned(),
        trusted_proxies: Vec::new(),
        session_origins: Vec::new(),
    };
    let access = Access::with_issuer(
        issuer.issuer(IssuerOptions::new()).await.unwrap(),
        &settings,
    )
    .unwrap();
    let _ = ISIS.set(Isis { issuer, access });
}

/// The access every listener of the run admits callers through.
pub(crate) fn access() -> Access {
    installed().access.clone()
}

/// A caller holding every Vox scope, whose credential lasts an hour.
fn acceptance_caller() -> Caller {
    let mut caller = Caller::new("acceptance", SubjectKind::User, Credential::UserKey);
    caller.scopes = Scope::ALL
        .iter()
        .map(|scope| scope.name().to_owned())
        .collect();
    caller.credential_expires = Some(SystemTime::now() + Duration::from_secs(3600));
    caller
}

/// A fresh assertion for the acceptance caller, valid for the minute ISIS
/// gives one.
pub(crate) fn assertion() -> String {
    installed()
        .issuer
        .assertion_for(AUDIENCE, &acceptance_caller())
        .unwrap()
}

/// The `x-isis-assertion` header line carrying a fresh assertion, for curl.
pub(crate) fn header() -> String {
    format!("x-isis-assertion: {}", assertion())
}
