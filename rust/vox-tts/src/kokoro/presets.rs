//! The Kokoro preset voices Vox serves and how a request selects one.

use std::sync::LazyLock;

use crate::{Error, Request, Result, Voice, VoiceInfo};

/// The voice used when a request names none.
pub(super) const DEFAULT: &str = "af_heart";

/// A Kokoro preset: its sherpa-onnx speaker ID, the voice it is listed as,
/// and the eSpeak NG voice that phonemizes its text.
pub(super) struct Preset {
    pub(super) speaker: i32,
    pub(super) espeak: &'static str,
    pub(super) info: VoiceInfo,
}

const fn preset(
    speaker: i32,
    id: &'static str,
    language: &'static str,
    espeak: &'static str,
    gender: &'static str,
) -> Preset {
    Preset {
        speaker,
        espeak,
        info: VoiceInfo {
            id,
            language,
            gender: Some(gender),
        },
    }
}

/// Kokoro v1.0 presets for the languages Vox serves, by their speaker IDs in
/// the bundled kokoro-multi-lang-v1_0 voice table.
pub(super) const PRESETS: &[Preset] = &[
    preset(0, "af_alloy", "en-us", "en-us", "female"),
    preset(1, "af_aoede", "en-us", "en-us", "female"),
    preset(2, "af_bella", "en-us", "en-us", "female"),
    preset(3, "af_heart", "en-us", "en-us", "female"),
    preset(4, "af_jessica", "en-us", "en-us", "female"),
    preset(5, "af_kore", "en-us", "en-us", "female"),
    preset(6, "af_nicole", "en-us", "en-us", "female"),
    preset(7, "af_nova", "en-us", "en-us", "female"),
    preset(8, "af_river", "en-us", "en-us", "female"),
    preset(9, "af_sarah", "en-us", "en-us", "female"),
    preset(10, "af_sky", "en-us", "en-us", "female"),
    preset(11, "am_adam", "en-us", "en-us", "male"),
    preset(12, "am_echo", "en-us", "en-us", "male"),
    preset(13, "am_eric", "en-us", "en-us", "male"),
    preset(14, "am_fenrir", "en-us", "en-us", "male"),
    preset(15, "am_liam", "en-us", "en-us", "male"),
    preset(16, "am_michael", "en-us", "en-us", "male"),
    preset(17, "am_onyx", "en-us", "en-us", "male"),
    preset(18, "am_puck", "en-us", "en-us", "male"),
    preset(19, "am_santa", "en-us", "en-us", "male"),
    preset(20, "bf_alice", "en-gb", "en-gb", "female"),
    preset(21, "bf_emma", "en-gb", "en-gb", "female"),
    preset(22, "bf_isabella", "en-gb", "en-gb", "female"),
    preset(23, "bf_lily", "en-gb", "en-gb", "female"),
    preset(24, "bm_daniel", "en-gb", "en-gb", "male"),
    preset(25, "bm_fable", "en-gb", "en-gb", "male"),
    preset(26, "bm_george", "en-gb", "en-gb", "male"),
    preset(27, "bm_lewis", "en-gb", "en-gb", "male"),
    preset(28, "ef_dora", "es", "es", "female"),
    preset(29, "em_alex", "es", "es", "male"),
    preset(30, "ff_siwis", "fr", "fr-fr", "female"),
    preset(31, "hf_alpha", "hi", "hi", "female"),
    preset(32, "hf_beta", "hi", "hi", "female"),
    preset(33, "hm_omega", "hi", "hi", "male"),
    preset(34, "hm_psi", "hi", "hi", "male"),
    preset(35, "if_sara", "it", "it", "female"),
    preset(36, "im_nicola", "it", "it", "male"),
    preset(42, "pf_dora", "pt", "pt-br", "female"),
    preset(43, "pm_alex", "pt", "pt-br", "male"),
    preset(44, "pm_santa", "pt", "pt-br", "male"),
];

/// The listing of every preset, in [`PRESETS`] order.
pub(super) static VOICES: LazyLock<Vec<VoiceInfo>> =
    LazyLock::new(|| PRESETS.iter().map(|preset| preset.info.clone()).collect());

/// The speaker ID and eSpeak NG voice for the request's voice and language.
///
/// Fails with [`Error::Unsupported`] for a reference voice, an unknown
/// preset, or a language the preset does not speak.
pub(super) fn speaker(request: &Request) -> Result<(i32, &'static str)> {
    let id = match &request.voice {
        Voice::Default => DEFAULT,
        Voice::Preset(id) => id,
        Voice::Reference(_) => return Err(Error::Unsupported("Kokoro does not clone voices")),
    };
    let preset = PRESETS
        .iter()
        .find(|preset| preset.info.id == id)
        .ok_or(Error::Unsupported("unknown Kokoro preset voice"))?;
    let requested = request.language.as_deref().unwrap_or_default();
    if preset.info.language_for(requested).is_none() {
        return Err(Error::Unsupported(
            "requested language does not match the Kokoro voice",
        ));
    }
    Ok((preset.speaker, preset.espeak))
}
