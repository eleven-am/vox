//! Capabilities granted by ISIS scopes and required by Vox operations.

use axum::http::Method;
use isis_sdk::Caller;

/// What a caller may do on the Vox resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Capability {
    /// Transcribe and annotate audio.
    Transcribe,
    /// Synthesize speech and list voices.
    Speak,
    /// Run conversations and RTC sessions.
    Converse,
    /// Read models, system memory and API metadata.
    Read,
    /// Manage saved voices, models and system memory.
    Admin,
}

const SCOPES: [(&str, &[Capability]); 4] = [
    (
        "vox:transcribe",
        &[Capability::Transcribe, Capability::Read],
    ),
    ("vox:speak", &[Capability::Speak, Capability::Read]),
    ("vox:converse", &[Capability::Converse, Capability::Read]),
    ("vox:admin", &[Capability::Admin, Capability::Read]),
];

impl Capability {
    /// The ISIS scopes that grant this capability.
    pub(crate) fn scope_names(self) -> impl Iterator<Item = &'static str> {
        SCOPES
            .into_iter()
            .filter_map(move |(name, capabilities)| capabilities.contains(&self).then_some(name))
    }

    /// Whether the verified caller holds a scope that grants this capability.
    pub(super) fn granted_by(self, caller: &Caller) -> bool {
        self.scope_names().any(|scope| caller.has_scope(scope))
    }

    /// The scope requirement described in a refusal.
    pub(super) fn requirement(self) -> String {
        let scopes = self.scope_names().collect::<Vec<_>>();
        match scopes.as_slice() {
            [] => unreachable!("every Vox capability has a granting scope"),
            [scope] => format!("scope {scope}"),
            scopes => format!("one of {}", scopes.join(", ")),
        }
    }
}

/// What a route or method requires of its caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// Anyone may call it.
    Open,
    /// The caller proves itself with a socket ticket the route redeems,
    /// because a browser socket cannot carry an ISIS credential.
    Ticket,
    /// The caller needs this capability.
    Requires(Capability),
}

const fn needs(capability: Capability) -> Rule {
    Rule::Requires(capability)
}

pub(crate) const HTTP_ROUTES: &[(&str, &str, Rule)] = &[
    ("GET", "/health", Rule::Open),
    ("GET", "/healthz", Rule::Open),
    ("GET", "/v1/health", Rule::Open),
    ("GET", "/readyz", Rule::Open),
    ("GET", "/openapi.json", needs(Capability::Read)),
    ("GET", "/v1/models", needs(Capability::Read)),
    ("GET", "/v1/models/loaded", needs(Capability::Read)),
    ("GET", "/v1/models/{*name}", needs(Capability::Read)),
    ("GET", "/v1/system/memory", needs(Capability::Read)),
    ("POST", "/v1/models/pull", needs(Capability::Admin)),
    ("POST", "/v1/models/unload_idle", needs(Capability::Admin)),
    ("POST", "/v1/models/{*name}", needs(Capability::Admin)),
    ("DELETE", "/v1/models/{*name}", needs(Capability::Admin)),
    ("POST", "/v1/system/trim", needs(Capability::Admin)),
    (
        "POST",
        "/v1/audio/transcriptions",
        needs(Capability::Transcribe),
    ),
    ("GET", "/v1/audio/stream", needs(Capability::Transcribe)),
    (
        "GET",
        "/v1/audio/transcriptions/stream",
        needs(Capability::Transcribe),
    ),
    ("POST", "/v1/audio/speech", needs(Capability::Speak)),
    ("GET", "/v1/audio/speech/stream", needs(Capability::Speak)),
    ("GET", "/v1/audio/voices", needs(Capability::Speak)),
    ("POST", "/v1/audio/voices", needs(Capability::Admin)),
    ("DELETE", "/v1/audio/voices/{id}", needs(Capability::Admin)),
    (
        "GET",
        "/v1/audio/voices/{id}/reference",
        needs(Capability::Admin),
    ),
    ("POST", "/v1/rtc/sessions", needs(Capability::Converse)),
    ("GET", "/v1/socket", Rule::Ticket),
    ("POST", "/v1/socket/tickets", needs(Capability::Converse)),
];

pub(crate) const GRPC_METHODS: &[(&str, Rule)] = &[
    ("/vox.HealthService/Health", Rule::Open),
    ("/vox.HealthService/ListLoaded", needs(Capability::Read)),
    ("/vox.ModelService/List", needs(Capability::Read)),
    ("/vox.ModelService/Show", needs(Capability::Read)),
    ("/vox.ModelService/Pull", needs(Capability::Admin)),
    ("/vox.ModelService/Delete", needs(Capability::Admin)),
    (
        "/vox.TranscriptionService/Transcribe",
        needs(Capability::Transcribe),
    ),
    (
        "/vox.TranscriptionService/Annotate",
        needs(Capability::Transcribe),
    ),
    (
        "/vox.StreamingService/StreamTranscribe",
        needs(Capability::Transcribe),
    ),
    ("/vox.SynthesisService/Synthesize", needs(Capability::Speak)),
    ("/vox.SynthesisService/ListVoices", needs(Capability::Speak)),
    (
        "/vox.SynthesisService/CreateVoice",
        needs(Capability::Admin),
    ),
    (
        "/vox.SynthesisService/DeleteVoice",
        needs(Capability::Admin),
    ),
    (
        "/vox.ConversationService/Converse",
        needs(Capability::Converse),
    ),
    ("/vox.RtcService/CreateSession", needs(Capability::Converse)),
    ("/vox.RtcService/Control", needs(Capability::Converse)),
    (
        "/grpc.reflection.v1alpha.ServerReflection/ServerReflectionInfo",
        needs(Capability::Read),
    ),
];

/// The rule for `method` on the route registered as `pattern`, such as
/// `/v1/models/{*name}`; `None` when the table does not list it. A `HEAD`
/// request has the rule of the `GET` route that answers it.
pub(crate) fn http_rule(method: &Method, pattern: &str) -> Option<Rule> {
    let method = if method == Method::HEAD {
        Method::GET
    } else {
        method.clone()
    };
    HTTP_ROUTES
        .iter()
        .find(|(listed_method, listed_pattern, _)| {
            *listed_method == method.as_str() && *listed_pattern == pattern
        })
        .map(|(_, _, rule)| *rule)
}

/// The rule for the gRPC method at `path`, such as `/vox.HealthService/Health`;
/// `None` when the table does not list it.
pub(crate) fn grpc_rule(path: &str) -> Option<Rule> {
    GRPC_METHODS
        .iter()
        .find(|(listed, _)| *listed == path)
        .map(|(_, rule)| *rule)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use prost::Message;
    use prost_types::FileDescriptorSet;

    use super::*;

    #[test]
    fn every_grpc_method_has_a_rule_and_no_rule_is_stale() {
        let descriptors = FileDescriptorSet::decode(crate::grpc::DESCRIPTORS).unwrap();
        let mut served = BTreeSet::from([
            "/grpc.reflection.v1alpha.ServerReflection/ServerReflectionInfo".to_owned(),
        ]);
        for file in descriptors
            .file
            .iter()
            .filter(|file| file.package() == "vox")
        {
            for service in &file.service {
                for method in &service.method {
                    served.insert(format!("/vox.{}/{}", service.name(), method.name()));
                }
            }
        }
        let listed: BTreeSet<String> = GRPC_METHODS
            .iter()
            .map(|(path, _)| (*path).to_owned())
            .collect();
        assert_eq!(listed, served);
    }

    #[test]
    fn no_route_or_method_is_listed_twice() {
        let routes: BTreeSet<_> = HTTP_ROUTES.iter().map(|(m, p, _)| (*m, *p)).collect();
        assert_eq!(routes.len(), HTTP_ROUTES.len());
        let methods: BTreeSet<_> = GRPC_METHODS.iter().map(|(path, _)| *path).collect();
        assert_eq!(methods.len(), GRPC_METHODS.len());
    }

    #[test]
    fn each_operation_capability_has_one_scope_and_all_four_grant_read() {
        let expected = [
            (Capability::Transcribe, "vox:transcribe"),
            (Capability::Speak, "vox:speak"),
            (Capability::Converse, "vox:converse"),
            (Capability::Admin, "vox:admin"),
        ];
        for (capability, scope) in expected {
            assert_eq!(capability.scope_names().collect::<Vec<_>>(), [scope]);
        }
        assert_eq!(
            Capability::Read.scope_names().collect::<BTreeSet<_>>(),
            expected.map(|(_, scope)| scope).into(),
        );
    }

    #[test]
    fn every_operation_keeps_its_expected_capability() {
        use Capability::*;
        use Rule::*;

        assert_eq!(
            HTTP_ROUTES,
            &[
                ("GET", "/health", Open),
                ("GET", "/healthz", Open),
                ("GET", "/v1/health", Open),
                ("GET", "/readyz", Open),
                ("GET", "/openapi.json", Requires(Read)),
                ("GET", "/v1/models", Requires(Read)),
                ("GET", "/v1/models/loaded", Requires(Read)),
                ("GET", "/v1/models/{*name}", Requires(Read)),
                ("GET", "/v1/system/memory", Requires(Read)),
                ("POST", "/v1/models/pull", Requires(Admin)),
                ("POST", "/v1/models/unload_idle", Requires(Admin)),
                ("POST", "/v1/models/{*name}", Requires(Admin)),
                ("DELETE", "/v1/models/{*name}", Requires(Admin)),
                ("POST", "/v1/system/trim", Requires(Admin)),
                ("POST", "/v1/audio/transcriptions", Requires(Transcribe),),
                ("GET", "/v1/audio/stream", Requires(Transcribe)),
                (
                    "GET",
                    "/v1/audio/transcriptions/stream",
                    Requires(Transcribe),
                ),
                ("POST", "/v1/audio/speech", Requires(Speak)),
                ("GET", "/v1/audio/speech/stream", Requires(Speak)),
                ("GET", "/v1/audio/voices", Requires(Speak)),
                ("POST", "/v1/audio/voices", Requires(Admin)),
                ("DELETE", "/v1/audio/voices/{id}", Requires(Admin)),
                ("GET", "/v1/audio/voices/{id}/reference", Requires(Admin),),
                ("POST", "/v1/rtc/sessions", Requires(Converse)),
                ("GET", "/v1/socket", Ticket),
                ("POST", "/v1/socket/tickets", Requires(Converse)),
            ]
        );
        assert_eq!(
            GRPC_METHODS,
            &[
                ("/vox.HealthService/Health", Open),
                ("/vox.HealthService/ListLoaded", Requires(Read)),
                ("/vox.ModelService/List", Requires(Read)),
                ("/vox.ModelService/Show", Requires(Read)),
                ("/vox.ModelService/Pull", Requires(Admin)),
                ("/vox.ModelService/Delete", Requires(Admin)),
                ("/vox.TranscriptionService/Transcribe", Requires(Transcribe),),
                ("/vox.TranscriptionService/Annotate", Requires(Transcribe),),
                (
                    "/vox.StreamingService/StreamTranscribe",
                    Requires(Transcribe),
                ),
                ("/vox.SynthesisService/Synthesize", Requires(Speak)),
                ("/vox.SynthesisService/ListVoices", Requires(Speak)),
                ("/vox.SynthesisService/CreateVoice", Requires(Admin),),
                ("/vox.SynthesisService/DeleteVoice", Requires(Admin),),
                ("/vox.ConversationService/Converse", Requires(Converse),),
                ("/vox.RtcService/CreateSession", Requires(Converse)),
                ("/vox.RtcService/Control", Requires(Converse)),
                (
                    "/grpc.reflection.v1alpha.ServerReflection/ServerReflectionInfo",
                    Requires(Read),
                ),
            ]
        );
    }

    #[test]
    fn rules_resolve_by_method_and_pattern() {
        assert_eq!(
            http_rule(&Method::DELETE, "/v1/models/{*name}"),
            Some(Rule::Requires(Capability::Admin))
        );
        assert_eq!(
            http_rule(&Method::GET, "/v1/models/{*name}"),
            Some(Rule::Requires(Capability::Read))
        );
        assert_eq!(http_rule(&Method::PUT, "/v1/models/{*name}"), None);
        assert_eq!(
            http_rule(&Method::HEAD, "/v1/models"),
            Some(Rule::Requires(Capability::Read))
        );
        assert_eq!(grpc_rule("/vox.HealthService/Health"), Some(Rule::Open));
        assert_eq!(grpc_rule("/vox.Nothing/At"), None);
    }
}
