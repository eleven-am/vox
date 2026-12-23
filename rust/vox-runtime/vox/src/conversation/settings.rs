//! Conversation settings resolved from a `session.update`.
//!
//! The runtime always detects speech with Silero and ends turns with Smart
//! Turn. It accepts Python Vox's configuration vocabulary for compatibility:
//! every Python turn profile and alias, the LiveKit detector names and the
//! numeric turn policy. Those choices do not change endpointing; the
//! `session.created` reply echoes the canonical profile name and reports only
//! the interruption switches the runtime applies.

use vox_stt::{ConversationOptions, SAMPLE_RATE};

use crate::grpc::wire::{ConversationSessionUpdate, ConversationTurnPolicy};

/// The voice activity detector every conversation uses.
pub(super) const VAD: &str = "silero";
/// The end-of-turn detector every conversation uses.
pub(super) const TURN_DETECTOR: &str = "smart-turn";
const DEFAULT_PROFILE: &str = "default";
const PROFILES: &[&str] = &[
    DEFAULT_PROFILE,
    "browser_default",
    "headset",
    "speakerphone",
    "noisy_room",
];
const PROFILE_ALIASES: &[(&str, &str)] = &[
    ("browser", "browser_default"),
    ("web", "browser_default"),
    ("headphones", "headset"),
    ("loudspeaker", "speakerphone"),
    ("speaker", "speakerphone"),
    ("noisy", "noisy_room"),
];
const VAD_NAMES: &[&str] = &["silero", "silero-onnx"];
const DETECTOR_NAMES: &[&str] = &[TURN_DETECTOR, "livekit", "livekit-eou", "eou"];

/// The settings of one conversation.
pub(super) struct Settings {
    /// The PCM rate of conversation audio.
    pub sample_rate: u32,
    /// The transcript language.
    pub language: String,
    /// Whether user speech may interrupt replies by default.
    pub allow_interruptions: bool,
    /// Whether partial transcripts may confirm an interruption.
    pub partial_interrupts: bool,
    /// The canonical turn-taking profile name.
    pub turn_profile: String,
    /// The recognizer options of the session.
    pub recognition: ConversationOptions,
}

impl Settings {
    /// Resolves the settings of a conversation from its `session.update`.
    ///
    /// Fails with a client-facing reason for an unknown VAD, turn detector or
    /// profile, or a sample rate outside 8–48 kHz. Numeric turn policy fields
    /// are accepted and not applied; only the two interruption switches are.
    pub fn from_update(update: ConversationSessionUpdate) -> Result<Self, &'static str> {
        if !known_name(&update.vad_backend, VAD_NAMES) {
            return Err("unsupported VAD backend; expected silero");
        }
        if !is_turn_detector(&update.turn_detector) {
            return Err("unsupported turn detector; expected smart-turn or livekit");
        }
        let turn_profile = canonical_profile(&update.turn_profile).ok_or(
            "unknown turn profile; expected default, browser_default, headset, speakerphone or noisy_room",
        )?;
        let sample_rate = if update.sample_rate == 0 {
            SAMPLE_RATE
        } else {
            update.sample_rate
        };
        if !(8_000..=48_000).contains(&sample_rate) {
            return Err("expected mono PCM at 8–48 kHz");
        }
        let policy = update.policy.unwrap_or_default();
        Ok(Self {
            sample_rate,
            language: if update.language.is_empty() {
                "en".into()
            } else {
                update.language
            },
            allow_interruptions: policy.allow_interrupt_while_speaking.unwrap_or(true),
            partial_interrupts: policy.partial_interrupts.unwrap_or(true),
            recognition: ConversationOptions {
                turn_previews: update.turn_previews,
                capture_context: update.speech_context,
                word_timestamps: update.include_word_timestamps,
            },
            turn_profile: turn_profile.into(),
        })
    }

    /// The turn policy in effect: the interruption switches, without the
    /// numeric fields the runtime does not apply.
    pub fn policy(&self) -> ConversationTurnPolicy {
        ConversationTurnPolicy {
            allow_interrupt_while_speaking: Some(self.allow_interruptions),
            partial_interrupts: Some(self.partial_interrupts),
            ..Default::default()
        }
    }
}

/// Whether a turn detector name is one a session may request.
pub(crate) fn is_turn_detector(name: &str) -> bool {
    known_name(name, DETECTOR_NAMES)
}

fn normalized(name: &str) -> String {
    name.trim().to_ascii_lowercase().replace('_', "-")
}

fn known_name(name: &str, known: &[&str]) -> bool {
    let name = normalized(name);
    name.is_empty() || known.contains(&name.as_str())
}

fn canonical_profile(name: &str) -> Option<&'static str> {
    let name = name.trim().to_ascii_lowercase();
    if name.is_empty() {
        return Some(DEFAULT_PROFILE);
    }
    PROFILE_ALIASES
        .iter()
        .find(|(alias, _)| *alias == name)
        .map(|(_, profile)| *profile)
        .or_else(|| PROFILES.iter().copied().find(|profile| *profile == name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversation_language_uses_the_configured_hint_or_english_default() {
        let defaults = Settings::from_update(ConversationSessionUpdate::default()).unwrap();
        assert_eq!(defaults.language, "en");
        let configured = Settings::from_update(ConversationSessionUpdate {
            language: "en-gb".into(),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(configured.language, "en-gb");
    }

    #[test]
    fn python_profiles_and_aliases_resolve_to_their_canonical_names() {
        for (requested, canonical) in [
            ("", "default"),
            ("default", "default"),
            ("Browser", "browser_default"),
            ("web", "browser_default"),
            ("headphones", "headset"),
            ("speaker", "speakerphone"),
            ("loudspeaker", "speakerphone"),
            ("noisy", "noisy_room"),
            ("noisy_room", "noisy_room"),
        ] {
            let settings = Settings::from_update(ConversationSessionUpdate {
                turn_profile: requested.into(),
                ..Default::default()
            })
            .unwrap();
            assert_eq!(settings.turn_profile, canonical, "{requested}");
        }
    }

    #[test]
    fn python_detectors_and_numeric_policy_are_accepted_without_changing_endpointing() {
        for detector in ["livekit", "LiveKit_EOU", "eou", "smart-turn", "smart_turn"] {
            let settings = Settings::from_update(ConversationSessionUpdate {
                turn_detector: detector.into(),
                vad_backend: "silero_onnx".into(),
                policy: Some(ConversationTurnPolicy {
                    vad_min_silence_ms: Some(800),
                    min_interrupt_words: Some(2),
                    allow_interrupt_while_speaking: Some(false),
                    ..Default::default()
                }),
                ..Default::default()
            })
            .unwrap();
            let policy = settings.policy();
            assert_eq!(policy.vad_min_silence_ms, None);
            assert_eq!(policy.min_interrupt_words, None);
            assert_eq!(policy.max_endpointing_delay_ms, None);
            assert_eq!(policy.allow_interrupt_while_speaking, Some(false));
        }
    }

    #[test]
    fn unknown_detectors_profiles_and_vads_are_rejected() {
        for update in [
            ConversationSessionUpdate {
                turn_detector: "ten".into(),
                ..Default::default()
            },
            ConversationSessionUpdate {
                turn_profile: "studio".into(),
                ..Default::default()
            },
            ConversationSessionUpdate {
                vad_backend: "webrtc".into(),
                ..Default::default()
            },
        ] {
            assert!(Settings::from_update(update).is_err());
        }
    }
}
