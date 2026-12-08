use vox_stt::{DEFAULT_LIVE_SILENCE_MS, SAMPLE_RATE};
use vox_tts::{Capabilities, Request, Usage, Voice};

use crate::grpc::wire::{
    ConversationResponseOutput, ConversationSessionUpdate, ConversationTurnPolicy,
};

const STT: &str = "parakeet-stt:tdt-0.6b-v3";
pub(super) struct Settings {
    pub sample_rate: u32,
    pub voice: String,
    pub language: String,
    pub allow_interruptions: bool,
    pub partial_interrupts: bool,
    pub turn_profile: String,
    pub turn_previews: bool,
}

pub(super) struct SynthesisOutput {
    pub effective: ConversationResponseOutput,
    pub request: Request,
}

impl Settings {
    pub fn from_update(
        update: ConversationSessionUpdate,
        tts: &Capabilities,
    ) -> Result<Self, &'static str> {
        if !allowed(&update.stt_model, STT)
            || !allowed(&update.tts_model, tts.model)
            || !allowed(&update.vad_backend, "silero")
            || !allowed(&update.turn_detector, "smart-turn")
            || !supported_language(&update.language)
            || !matches!(update.turn_profile.as_str(), "" | "default")
        {
            return Err("unsupported conversation model, detector, language, or profile");
        }
        if update.include_word_timestamps || update.speech_context {
            return Err(
                "word timestamps and speech context are unavailable for this conversation service",
            );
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
        if policy
            .vad_min_silence_ms
            .is_some_and(|ms| ms != DEFAULT_LIVE_SILENCE_MS)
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
        let voice = if update.voice.is_empty() {
            tts.default_voice
                .ok_or("synthesis model has no default preset")?
                .into()
        } else {
            update.voice
        };
        let preset = tts
            .presets
            .iter()
            .find(|preset| preset.id == voice)
            .ok_or("unsupported synthesis voice")?;
        if !matches!(update.language.as_str(), "" | "en") && update.language != preset.language {
            return Err("requested language does not match the synthesis voice");
        }
        Ok(Self {
            sample_rate,
            voice,
            language: if update.language.is_empty() {
                "en".into()
            } else {
                update.language
            },
            allow_interruptions: policy.allow_interrupt_while_speaking.unwrap_or(true),
            partial_interrupts: policy.partial_interrupts.unwrap_or(true),
            turn_previews: update.turn_previews,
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
            vad_min_silence_ms: Some(DEFAULT_LIVE_SILENCE_MS),
            ..Default::default()
        }
    }

    pub fn output(
        &self,
        output: Option<ConversationResponseOutput>,
        tts: &Capabilities,
    ) -> Result<SynthesisOutput, &'static str> {
        let output = output.unwrap_or_default();
        let model = output.model.as_deref().unwrap_or(tts.model);
        let voice = output.voice.as_deref().unwrap_or(&self.voice);
        let language = output.language.as_deref().unwrap_or(&self.language);
        let speed = output.speed.unwrap_or(1.0);
        if model != tts.model
            || !supported_language(language)
            || output
                .params
                .is_some_and(|params| !params.fields.is_empty())
        {
            return Err("unsupported synthesis model, language, or parameters");
        }
        let request = Request {
            usage: Usage::Reply,
            voice: Voice::Preset(voice.to_owned()),
            speed,
            language: Some(language.to_owned()),
        };
        let effective = ConversationResponseOutput {
            model: Some(model.into()),
            voice: Some(voice.into()),
            language: Some(language.into()),
            speed: Some(speed),
            params: None,
        };
        Ok(SynthesisOutput { effective, request })
    }
}

fn allowed(value: &str, expected: &str) -> bool {
    value.is_empty() || value == expected
}

fn supported_language(value: &str) -> bool {
    matches!(value, "" | "en" | "en-us" | "en-gb")
}

#[cfg(test)]
mod tests {
    use super::*;
    use vox_tts::VoiceInfo;

    fn test_synthesizer() -> Capabilities {
        Capabilities {
            model: "test-model",
            sample_rate: 24_000,
            presets: &[VoiceInfo {
                id: "reader",
                language: "en-gb",
            }],
            default_voice: Some("reader"),
            reference_voice: false,
        }
    }

    #[test]
    fn configuration_derives_the_voice_and_silence_from_their_owners() {
        let tts = test_synthesizer();
        let settings = Settings::from_update(ConversationSessionUpdate::default(), &tts).unwrap();
        let output = settings.output(None, &tts).unwrap();
        assert_eq!(output.effective.model.as_deref(), Some(tts.model));
        assert_eq!(output.effective.voice.as_deref(), tts.default_voice);
        assert_eq!(
            settings.policy().vad_min_silence_ms,
            Some(DEFAULT_LIVE_SILENCE_MS)
        );
    }

    #[test]
    fn unsupported_configuration_is_not_silently_substituted() {
        let tts = test_synthesizer();
        assert!(Settings::from_update(
            ConversationSessionUpdate {
                turn_detector: "livekit".into(),
                ..Default::default()
            },
            &tts
        )
        .is_err());
        assert!(Settings::from_update(
            ConversationSessionUpdate {
                language: "en-us".into(),
                ..Default::default()
            },
            &tts
        )
        .is_err());
    }
}
