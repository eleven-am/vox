use serde::Serialize;

use crate::speech::PARAKEET_MODEL;
use vox_tts::KOKORO_MODEL;

#[derive(Serialize)]
pub(crate) struct Health {
    pub status: &'static str,
}

pub(crate) fn health() -> Health {
    Health { status: "ok" }
}

#[derive(Serialize)]
pub(crate) struct Readiness {
    status: &'static str,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub unhealthy_models: Vec<&'static str>,
}

impl Readiness {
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
    use super::*;
    use serde_json::{json, to_value};

    #[test]
    fn probes_use_python_payloads_and_omit_empty_unhealthy_models() {
        assert_eq!(to_value(health()).unwrap(), json!({"status":"ok"}));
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
