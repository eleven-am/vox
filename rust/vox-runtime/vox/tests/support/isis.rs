//! A fake ISIS in front of a running Vox, shared by the acceptance tests:
//! it mints the assertions the proxy would forward and verifies them through
//! the server's own access.

use std::{
    sync::OnceLock,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use isis_sdk::{
    testing::{FakeIssuer, TYPE_ASSERTION},
    Caller, Credential, IssuerOptions, SubjectKind,
};
use serde_json::json;
use vox::access::{Access, Admission};

const AUDIENCE: &str = "https://vox.test";

/// Covers subprocesses that open later requests after waiting for GPU audio.
#[allow(dead_code, reason = "only HTTP audio acceptance batches assertions")]
const SUBPROCESS_ASSERTION_TTL: Duration = Duration::from_secs(5 * 60);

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

fn public_url(target: &str) -> String {
    let uri: axum::http::Uri = target.parse().unwrap();
    format!("{AUDIENCE}{}", uri.path())
}

/// A fresh assertion for one request to the acceptance server.
fn assertion(method: &str, target: &str) -> String {
    installed()
        .issuer
        .assertion_bound_to(AUDIENCE, &acceptance_caller(), method, &public_url(target))
        .unwrap()
}

/// Fresh assertions for a subprocess making several requests in order.
#[allow(
    dead_code,
    reason = "the voice acceptance binary makes individual requests"
)]
pub(crate) fn assertions(
    requests: impl IntoIterator<Item = (&'static str, &'static str)>,
) -> String {
    let issuer = &installed().issuer;
    let caller = acceptance_caller();
    let credential_expiry = caller
        .credential_expires
        .unwrap()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let assertions: Vec<_> = requests
        .into_iter()
        .map(|(method, target)| {
            let mut claims = issuer.standard_claims(AUDIENCE, SUBPROCESS_ASSERTION_TTL);
            claims.extend([
                ("sub".into(), json!(caller.subject)),
                ("subject_type".into(), json!("user")),
                ("credential".into(), json!(caller.credential.as_str())),
                ("scope".into(), json!(caller.scopes.join(" "))),
                ("credential_exp".into(), json!(credential_expiry)),
                ("htm".into(), json!(method)),
                ("htu".into(), json!(public_url(target))),
            ]);
            issuer.sign(TYPE_ASSERTION, claims).unwrap()
        })
        .collect();
    serde_json::to_string(&assertions).unwrap()
}

/// The header to forward for this HTTP request.
pub(crate) fn header(method: &str, target: &str) -> String {
    format!("x-isis-assertion: {}", assertion(method, target))
}

/// A gRPC message with an assertion bound to the method that will receive it.
pub(crate) fn grpc_request<T>(path: &str, value: T) -> tonic::Request<T> {
    let mut request = tonic::Request::new(value);
    request
        .metadata_mut()
        .insert("x-isis-assertion", assertion("POST", path).parse().unwrap());
    request
}
