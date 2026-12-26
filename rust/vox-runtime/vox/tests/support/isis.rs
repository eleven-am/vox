//! A fake ISIS in front of a running Vox, shared by the acceptance tests:
//! it mints the assertions the proxy would forward and verifies them through
//! the server's own access.

use std::{
    sync::OnceLock,
    time::{Duration, SystemTime},
};

use isis_sdk::{testing::FakeIssuer, Caller, Credential, IssuerOptions, SubjectKind};
use vox::access::{Access, Admission};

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
    let admission = Admission {
        audience: AUDIENCE.to_owned(),
        trusted_proxies: Vec::new(),
        session_origins: Vec::new(),
    };
    let access = Access::with_issuer(
        issuer.issuer(IssuerOptions::new()).await.unwrap(),
        &admission,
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
    caller.scopes = ["vox:transcribe", "vox:speak", "vox:converse", "vox:admin"]
        .into_iter()
        .map(str::to_owned)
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

/// Distinct assertions for a subprocess making several requests.
#[allow(dead_code)]
pub(crate) fn assertions(count: usize) -> String {
    let issuer = &installed().issuer;
    let caller = acceptance_caller();
    let assertions: Vec<_> = (0..count)
        .map(|_| {
            let mut claims = issuer.standard_claims(AUDIENCE, Duration::from_secs(5 * 60));
            claims.extend([
                ("sub".into(), serde_json::json!(caller.subject)),
                (
                    "credential".into(),
                    serde_json::json!(caller.credential.as_str()),
                ),
                ("subject_type".into(), serde_json::json!("user")),
                ("scope".into(), serde_json::json!(caller.scopes.join(" "))),
            ]);
            issuer
                .sign(isis_sdk::testing::TYPE_ASSERTION, claims)
                .unwrap()
        })
        .collect();
    serde_json::to_string(&assertions).unwrap()
}

/// The `x-isis-assertion` header line carrying a fresh assertion, for curl.
pub(crate) fn header() -> String {
    format!("x-isis-assertion: {}", assertion())
}
