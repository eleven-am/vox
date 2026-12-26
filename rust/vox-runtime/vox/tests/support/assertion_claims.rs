//! Shared request-bound claims for explicit-lifetime ISIS test assertions.

use std::time::{Duration, UNIX_EPOCH};

use isis_sdk::{testing::FakeIssuer, Caller, SubjectKind};
use serde_json::{json, Map, Value};

/// The minimal caller claims these fixtures use, bound to one HTTP request.
pub(crate) fn bound_claims(
    issuer: &FakeIssuer,
    audience: &str,
    caller: &Caller,
    method: &str,
    url: &str,
    lifetime: Duration,
) -> Map<String, Value> {
    let mut claims = issuer.standard_claims(audience, lifetime);
    let kind = match caller.kind {
        SubjectKind::User => "user",
        SubjectKind::Service => "service",
    };
    claims.extend([
        ("sub".into(), json!(caller.subject)),
        ("subject_type".into(), json!(kind)),
        ("credential".into(), json!(caller.credential.as_str())),
        ("scope".into(), json!(caller.scopes.join(" "))),
        ("htm".into(), json!(method)),
        ("htu".into(), json!(url)),
    ]);
    if let Some(expiry) = caller
        .credential_expires
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
    {
        claims.insert("credential_exp".into(), json!(expiry.as_secs()));
    }
    claims
}
