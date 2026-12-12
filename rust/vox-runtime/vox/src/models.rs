use serde::Serialize;

use crate::{speech, Vox};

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

impl Vox {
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
