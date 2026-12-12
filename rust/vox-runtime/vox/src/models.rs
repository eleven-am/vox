use serde::Serialize;

use crate::{speech, Vox};

pub(crate) fn canonical_name(name: &str) -> &str {
    match name {
        "parakeet" | "parakeet-stt" | "parakeet:tdt-0.6b-v3" | "parakeet-stt-onnx:tdt-0.6b-v3" => {
            speech::PARAKEET_MODEL
        }
        "kokoro" | "kokoro-tts" | "kokoro:v1.0" | "kokoro-tts-onnx:v1.0" => vox_tts::KOKORO_MODEL,
        "chatterbox" | "chatterbox-tts" | "chatterbox-tts-turbo" | "chatterbox:0.1.7" => {
            vox_tts::CHATTERBOX_MODEL
        }
        name => name,
    }
}

#[derive(Serialize)]
pub(crate) struct Model {
    pub name: &'static str,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub format: &'static str,
    pub architecture: &'static str,
    pub size_bytes: u64,
    pub description: &'static str,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_model_aliases_do_not_substitute_other_versions() {
        assert_eq!(
            canonical_name("parakeet:tdt-0.6b-v3"),
            speech::PARAKEET_MODEL
        );
        assert_eq!(canonical_name("kokoro"), vox_tts::KOKORO_MODEL);
        assert_eq!(
            canonical_name("chatterbox:0.1.7"),
            vox_tts::CHATTERBOX_MODEL
        );
        for unavailable in [
            "parakeet:tdt-1.1b",
            "parakeet:tdt-0.6b",
            "kokoro:v2",
            "chatterbox-multilingual",
        ] {
            assert_eq!(canonical_name(unavailable), unavailable);
        }
    }
}

impl Vox {
    pub(crate) fn bundled_model(&self, name: &str) -> Option<Model> {
        self.models()
            .find(|model| model.name == canonical_name(name))
    }

    pub(crate) fn models(&self) -> impl Iterator<Item = Model> + '_ {
        std::iter::once(Model {
            name: speech::PARAKEET_MODEL,
            kind: "stt",
            format: "onnx",
            architecture: "parakeet-tdt",
            size_bytes: 0,
            description: "CUDA transcription",
        })
        .chain(self.tts.configured_models().map(|model| Model {
            name: model.model,
            kind: "tts",
            format: "onnx",
            architecture: model.model.split(':').next().unwrap_or(model.model),
            size_bytes: 0,
            description: if model.reference_voice {
                "CUDA synthesis with reference voices"
            } else {
                "CUDA synthesis with preset voices"
            },
        }))
    }
}

#[derive(Serialize)]
pub(crate) struct PullStatus {
    pub status: &'static str,
    pub error: &'static str,
}

pub(crate) fn reject_bundled_pull(name: &str) -> PullStatus {
    PullStatus {
        status: "error",
        error: if name.trim().is_empty() {
            "Model name is required"
        } else {
            "This server uses bundled models and cannot pull models"
        },
    }
}
