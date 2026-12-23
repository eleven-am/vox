use vox_stt::{ConversationOptions, SAMPLE_RATE};

use crate::grpc::wire::{ConversationSessionUpdate, ConversationTurnPolicy};

pub(super) const VAD: &str = "silero";
pub(super) const TURN_DETECTOR: &str = "smart-turn";
pub(super) struct Settings {
    pub sample_rate: u32,
    pub language: String,
    pub allow_interruptions: bool,
    pub partial_interrupts: bool,
    pub turn_profile: String,
    pub recognition: ConversationOptions,
}

impl Settings {
    pub fn from_update(update: ConversationSessionUpdate) -> Result<Self, &'static str> {
        if !allowed(&update.vad_backend, VAD)
            || !allowed(&update.turn_detector, TURN_DETECTOR)
            || !matches!(
                update.turn_profile.as_str(),
                "" | "default" | "browser_default"
            )
        {
            return Err("unsupported detector or profile");
        }
        let sample_rate = if update.sample_rate == 0 {
            SAMPLE_RATE
        } else {
            update.sample_rate
        };
        if !(8_000..=48_000).contains(&sample_rate) {
            return Err("expected mono PCM at 8–48 kHz");
        }
        let policy = update.policy.unwrap_or_default();
        if policy.vad_min_silence_ms.is_some()
            || policy.min_interrupt_duration_ms.is_some()
            || policy.max_endpointing_delay_ms.is_some()
            || policy.false_interruption_timeout_ms.is_some()
            || policy.min_interrupt_words.is_some()
            || policy.dynamic_endpointing.is_some()
            || policy.min_endpointing_delay_ms.is_some()
            || policy.speaking_interrupt_min_duration_ms.is_some()
            || policy.speaking_interrupt_min_words.is_some()
            || policy.self_echo_min_words.is_some()
            || policy.self_echo_min_overlap.is_some()
            || policy.aec_warmup_ms.is_some()
            || policy.backchannel_end_cooldown_ms.is_some()
        {
            return Err("this conversation service does not support custom numeric turn policy");
        }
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
            turn_profile: if update.turn_profile.is_empty() {
                "default".into()
            } else {
                update.turn_profile
            },
        })
    }

    pub fn policy(&self) -> ConversationTurnPolicy {
        ConversationTurnPolicy {
            allow_interrupt_while_speaking: Some(self.allow_interruptions),
            partial_interrupts: Some(self.partial_interrupts),
            ..Default::default()
        }
    }
}

fn allowed(value: &str, expected: &str) -> bool {
    value.is_empty() || value == expected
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
    fn conversation_policy_does_not_advertise_a_silence_commit_delay() {
        let settings = Settings::from_update(ConversationSessionUpdate::default()).unwrap();
        assert_eq!(settings.policy().vad_min_silence_ms, None);
        assert_eq!(settings.policy().max_endpointing_delay_ms, None);
    }

    #[test]
    fn unsupported_configuration_is_not_silently_substituted() {
        assert!(Settings::from_update(ConversationSessionUpdate {
            turn_detector: "livekit".into(),
            ..Default::default()
        })
        .is_err());
        assert!(Settings::from_update(ConversationSessionUpdate {
            policy: Some(ConversationTurnPolicy {
                vad_min_silence_ms: Some(800),
                ..Default::default()
            }),
            ..Default::default()
        })
        .is_err());
    }
}
