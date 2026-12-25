//! A fake ISIS in front of the running Vox: it mints the assertions the
//! proxy would forward and verifies them through the server's own access.

use std::sync::OnceLock;

use isis_sdk::{testing::FakeIssuer, Caller, Credential, IssuerOptions, SubjectKind};
use std::time::{Duration, SystemTime};
use vox::access::Access;

const AUDIENCE: &str = "https://vox.test";
const SCOPES: [&str; 6] = [
    "vox:transcribe",
    "vox:speak",
    "vox:voices.write",
    "vox:conversation",
    "vox:models.read",
    "vox:admin",
];

struct Isis {
    issuer: FakeIssuer,
    access: Access,
}

static ISIS: OnceLock<Isis> = OnceLock::new();

/// Starts the fake ISIS the acceptance run authenticates against.
pub(crate) async fn install() {
    let issuer = FakeIssuer::new().unwrap();
    let access = Access::new(
        issuer.issuer(IssuerOptions::new()).await.unwrap(),
        AUDIENCE,
        Vec::new(),
    )
    .unwrap();
    assert!(ISIS.set(Isis { issuer, access }).is_ok());
}

/// The access every listener of the run admits callers through.
pub(crate) fn access() -> Access {
    ISIS.get()
        .expect("install the fake ISIS first")
        .access
        .clone()
}

/// A fresh assertion for a caller holding every Vox scope, valid for the
/// minute ISIS gives one.
pub(crate) fn assertion() -> String {
    let isis = ISIS.get().expect("install the fake ISIS first");
    let mut caller = Caller::new("acceptance", SubjectKind::User, Credential::UserKey);
    caller.scopes = SCOPES.iter().map(|scope| (*scope).to_owned()).collect();
    caller.credential_expires = Some(SystemTime::now() + Duration::from_secs(3600));
    isis.issuer.assertion_for(AUDIENCE, &caller).unwrap()
}

/// The `x-isis-assertion` header line carrying a fresh assertion, for curl.
pub(crate) fn header() -> String {
    format!("x-isis-assertion: {}", assertion())
}
