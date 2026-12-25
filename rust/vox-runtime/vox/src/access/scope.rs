//! The scopes Vox asks of callers, and the one table saying which scope each
//! HTTP route and gRPC method needs. The HTTP and gRPC layers both read it.

use axum::http::Method;

/// What a caller may be granted on the Vox resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    /// Transcribe audio: recordings, live and recording streams.
    Transcribe,
    /// Synthesize speech and list voices.
    Speak,
    /// Register, delete and download saved voices.
    VoicesWrite,
    /// Run conversations and RTC sessions.
    Conversation,
    /// Read the model catalog, memory use and the API document.
    ModelsRead,
    /// Pull, delete, unload and trim models.
    Admin,
}

impl Scope {
    /// Every scope Vox asks of callers.
    pub const ALL: [Scope; 6] = [
        Self::Transcribe,
        Self::Speak,
        Self::VoicesWrite,
        Self::Conversation,
        Self::ModelsRead,
        Self::Admin,
    ];

    /// The scope as ISIS grants it, such as `vox:transcribe`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Transcribe => "vox:transcribe",
            Self::Speak => "vox:speak",
            Self::VoicesWrite => "vox:voices.write",
            Self::Conversation => "vox:conversation",
            Self::ModelsRead => "vox:models.read",
            Self::Admin => "vox:admin",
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
    /// The caller needs this scope.
    Scope(Scope),
}

const fn needs(scope: Scope) -> Rule {
    Rule::Scope(scope)
}

pub(crate) const HTTP_ROUTES: &[(&str, &str, Rule)] = &[
    ("GET", "/health", Rule::Open),
    ("GET", "/healthz", Rule::Open),
    ("GET", "/v1/health", Rule::Open),
    ("GET", "/readyz", Rule::Open),
    ("GET", "/openapi.json", needs(Scope::ModelsRead)),
    ("GET", "/v1/models", needs(Scope::ModelsRead)),
    ("GET", "/v1/models/loaded", needs(Scope::ModelsRead)),
    ("GET", "/v1/models/{*name}", needs(Scope::ModelsRead)),
    ("GET", "/v1/system/memory", needs(Scope::ModelsRead)),
    ("POST", "/v1/models/pull", needs(Scope::Admin)),
    ("POST", "/v1/models/unload_idle", needs(Scope::Admin)),
    ("POST", "/v1/models/{*name}", needs(Scope::Admin)),
    ("DELETE", "/v1/models/{*name}", needs(Scope::Admin)),
    ("POST", "/v1/system/trim", needs(Scope::Admin)),
    ("POST", "/v1/audio/transcriptions", needs(Scope::Transcribe)),
    ("GET", "/v1/audio/stream", needs(Scope::Transcribe)),
    (
        "GET",
        "/v1/audio/transcriptions/stream",
        needs(Scope::Transcribe),
    ),
    ("POST", "/v1/audio/speech", needs(Scope::Speak)),
    ("GET", "/v1/audio/speech/stream", needs(Scope::Speak)),
    ("GET", "/v1/audio/voices", needs(Scope::Speak)),
    ("POST", "/v1/audio/voices", needs(Scope::VoicesWrite)),
    ("DELETE", "/v1/audio/voices/{id}", needs(Scope::VoicesWrite)),
    (
        "GET",
        "/v1/audio/voices/{id}/reference",
        needs(Scope::VoicesWrite),
    ),
    ("POST", "/v1/rtc/sessions", needs(Scope::Conversation)),
    ("GET", "/v1/socket", Rule::Ticket),
    ("POST", "/v1/socket/tickets", needs(Scope::Conversation)),
];

pub(crate) const GRPC_METHODS: &[(&str, Rule)] = &[
    ("/vox.HealthService/Health", Rule::Open),
    ("/vox.HealthService/ListLoaded", needs(Scope::ModelsRead)),
    ("/vox.ModelService/List", needs(Scope::ModelsRead)),
    ("/vox.ModelService/Show", needs(Scope::ModelsRead)),
    ("/vox.ModelService/Pull", needs(Scope::Admin)),
    ("/vox.ModelService/Delete", needs(Scope::Admin)),
    (
        "/vox.TranscriptionService/Transcribe",
        needs(Scope::Transcribe),
    ),
    (
        "/vox.TranscriptionService/Annotate",
        needs(Scope::Transcribe),
    ),
    (
        "/vox.StreamingService/StreamTranscribe",
        needs(Scope::Transcribe),
    ),
    ("/vox.SynthesisService/Synthesize", needs(Scope::Speak)),
    ("/vox.SynthesisService/ListVoices", needs(Scope::Speak)),
    (
        "/vox.SynthesisService/CreateVoice",
        needs(Scope::VoicesWrite),
    ),
    (
        "/vox.SynthesisService/DeleteVoice",
        needs(Scope::VoicesWrite),
    ),
    (
        "/vox.ConversationService/Converse",
        needs(Scope::Conversation),
    ),
    ("/vox.RtcService/CreateSession", needs(Scope::Conversation)),
    ("/vox.RtcService/Control", needs(Scope::Conversation)),
    (
        "/grpc.reflection.v1alpha.ServerReflection/ServerReflectionInfo",
        needs(Scope::ModelsRead),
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

    const fn position(scope: Scope) -> usize {
        match scope {
            Scope::Transcribe => 0,
            Scope::Speak => 1,
            Scope::VoicesWrite => 2,
            Scope::Conversation => 3,
            Scope::ModelsRead => 4,
            Scope::Admin => 5,
        }
    }

    #[test]
    fn all_lists_every_scope_once() {
        let positions: Vec<usize> = Scope::ALL.iter().map(|scope| position(*scope)).collect();
        assert_eq!(positions, (0..Scope::ALL.len()).collect::<Vec<_>>());
    }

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
    fn scopes_are_named_as_isis_grants_them() {
        let names: BTreeSet<_> = [
            Scope::Transcribe,
            Scope::Speak,
            Scope::VoicesWrite,
            Scope::Conversation,
            Scope::ModelsRead,
            Scope::Admin,
        ]
        .map(Scope::name)
        .into();
        assert_eq!(
            names,
            BTreeSet::from([
                "vox:admin",
                "vox:conversation",
                "vox:models.read",
                "vox:speak",
                "vox:transcribe",
                "vox:voices.write",
            ])
        );
    }

    #[test]
    fn rules_resolve_by_method_and_pattern() {
        assert_eq!(
            http_rule(&Method::DELETE, "/v1/models/{*name}"),
            Some(Rule::Scope(Scope::Admin))
        );
        assert_eq!(
            http_rule(&Method::GET, "/v1/models/{*name}"),
            Some(Rule::Scope(Scope::ModelsRead))
        );
        assert_eq!(http_rule(&Method::PUT, "/v1/models/{*name}"), None);
        assert_eq!(
            http_rule(&Method::HEAD, "/v1/models"),
            Some(Rule::Scope(Scope::ModelsRead))
        );
        assert_eq!(grpc_rule("/vox.HealthService/Health"), Some(Rule::Open));
        assert_eq!(grpc_rule("/vox.Nothing/At"), None);
    }
}
