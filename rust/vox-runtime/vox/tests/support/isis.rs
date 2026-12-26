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
#[allow(dead_code)]
pub(crate) fn assertions(
    requests: impl IntoIterator<Item = (&'static str, &'static str)>,
) -> String {
    let issuer = &installed().issuer;
    let caller = acceptance_caller();
    let assertions: Vec<_> = requests
        .into_iter()
        .map(|(method, target)| {
            let mut claims = issuer.standard_claims(AUDIENCE, Duration::from_secs(5 * 60));
            claims.extend([
                ("sub".into(), serde_json::json!(caller.subject)),
                (
                    "credential".into(),
                    serde_json::json!(caller.credential.as_str()),
                ),
                ("subject_type".into(), serde_json::json!("user")),
                ("scope".into(), serde_json::json!(caller.scopes.join(" "))),
                ("htm".into(), serde_json::json!(method)),
                ("htu".into(), serde_json::json!(public_url(target))),
            ]);
            issuer
                .sign(isis_sdk::testing::TYPE_ASSERTION, claims)
                .unwrap()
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
