//! The health and readiness probe answers.

use serde::Serialize;
use vox_tts::KOKORO_MODEL;

use crate::{access::Keys, speech::PARAKEET_MODEL};

/// The liveness answer, `{"status":"ok"}`, with a `detail` while ISIS's keys
/// are not loaded.
#[derive(Serialize)]
pub(crate) struct Health {
    /// Always `ok` while the server answers.
    pub status: &'static str,
    /// What is degraded while the server stays up.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<&'static str>,
}

/// The liveness answer, noting ISIS keys that are not loaded.
pub(crate) fn health(keys: Keys) -> Health {
    Health {
        status: "ok",
        detail: keys.detail(),
    }
}

/// The readiness answer: `ok`, or `unavailable` with the models that are
/// not ready.
#[derive(Serialize)]
pub(crate) struct Readiness {
    status: &'static str,
    /// The bundled models that cannot serve requests.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub unhealthy_models: Vec<&'static str>,
}

impl Readiness {
    /// Readiness from whether recognition and the default synthesis engine
    /// are ready.
    pub fn from_engines(recognition: bool, default_synthesis: bool) -> Self {
        let unhealthy_models = [
            (PARAKEET_MODEL, recognition),
            (KOKORO_MODEL, default_synthesis),
        ]
        .into_iter()
        .filter_map(|(model, ready)| (!ready).then_some(model))
        .collect::<Vec<_>>();
        let status = if unhealthy_models.is_empty() {
            "ok"
        } else {
            "unavailable"
        };
        Self {
            status,
            unhealthy_models,
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{json, to_value};

    use super::*;

    #[test]
    fn probes_use_python_payloads_and_omit_empty_unhealthy_models() {
        assert_eq!(
            to_value(health(Keys::Loaded)).unwrap(),
            json!({"status":"ok"})
        );
        assert_eq!(
            to_value(health(Keys::NotLoaded)).unwrap(),
            json!({"status":"ok","detail":"isis keys not loaded"})
        );
        assert_eq!(
            to_value(Readiness::from_engines(true, true)).unwrap(),
            json!({"status":"ok"})
        );
        assert_eq!(
            to_value(Readiness::from_engines(false, true)).unwrap(),
            json!({"status":"unavailable","unhealthy_models":[PARAKEET_MODEL]})
        );
        assert_eq!(
            to_value(Readiness::from_engines(true, false)).unwrap(),
            json!({"status":"unavailable","unhealthy_models":[KOKORO_MODEL]})
        );
    }
}
