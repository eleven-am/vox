//! The names Python Vox clients use for the bundled models.

use crate::speech;

/// The bundled model `name` stands for, or `name` itself when it is not a
/// known alias. Aliases never substitute another model version.
pub(super) fn canonical_name(name: &str) -> &str {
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
