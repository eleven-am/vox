//! A fake ISIS in front of a running Vox, shared by the acceptance tests:
//! it mints the assertions the proxy would forward and verifies them through
//! the server's own access.

use std::{
    sync::OnceLock,
    time::{Duration, SystemTime},
};

use isis_sdk::{
    testing::{FakeIssuer, TYPE_ASSERTION},
    Caller, Credential, IssuerOptions, SubjectKind,
};
use vox::access::{Access, Admission};

#[path = "../../src/access/testing/assertion_claims.rs"]
mod assertion_claims;

use assertion_claims::bound_claims;

const AUDIENCE: &str = "https://vox.test";

/// Covers subprocesses that open later requests after waiting for GPU audio.
#[allow(dead_code, reason = "only HTTP audio acceptance batches assertions")]
const SUBPROCESS_ASSERTION_TTL: Duration = Duration::from_secs(5 * 60);

pub(crate) struct Isis {
    issuer: FakeIssuer,
    access: Access,
}

static ISIS: OnceLock<Isis> = OnceLock::new();

fn installed() -> &'static Isis {
    ISIS.get().expect("install the fake ISIS first")
}

impl Isis {
    /// A fake gateway for one instance of Vox.
    pub(crate) async fn new() -> Self {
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
        Self { issuer, access }
    }

    /// The access configuration matching this gateway's signing key.
    pub(crate) fn access(&self) -> Access {
        self.access.clone()
    }

    /// An assertion for the supplied user's or service's request.
    pub(crate) fn assertion(&self, caller: &Caller, method: &str, target: &str) -> String {
        self.issuer
            .assertion_bound_to(AUDIENCE, caller, method, &public_url(target))
            .unwrap()
    }

    /// Mints the deadline-free assertion an exchanged service socket token produces.
    #[allow(dead_code, reason = "only RTC rescue exercises a service socket token")]
    pub(crate) fn service_assertion(
        &self,
        subject: &str,
        scope: &str,
        method: &str,
        target: &str,
    ) -> String {
        let mut caller = Caller::new(subject, SubjectKind::Service, Credential::Oauth);
        caller.scopes.push(scope.to_owned());
        self.assertion(&caller, method, target)
    }
}

/// Starts the fake ISIS the acceptance run authenticates against; later
/// calls keep the one already running.
pub(crate) async fn install() {
    if ISIS.get().is_none() {
        let _ = ISIS.set(Isis::new().await);
    }
}

/// The access every listener of the run admits callers through.
pub(crate) fn access() -> Access {
    installed().access()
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
    installed().assertion(&acceptance_caller(), method, target)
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
    let assertions: Vec<_> = requests
        .into_iter()
        .map(|(method, target)| {
            let claims = bound_claims(
                issuer,
                AUDIENCE,
                &caller,
                method,
                &public_url(target),
                SUBPROCESS_ASSERTION_TTL,
            );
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
