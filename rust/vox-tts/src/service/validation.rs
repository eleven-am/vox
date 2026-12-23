//! The service-level rules every synthesis request must meet.

use crate::{Capabilities, Error, ReferenceVoice, Request, Result, Voice};

/// Checks the speed, language tag and voice of `request` against `capabilities`.
pub(super) fn validate_request(capabilities: &Capabilities, request: &Request) -> Result<()> {
    if !(0.5..=2.0).contains(&request.speed) {
        return Err(Error::Invalid("speed must be between 0.5 and 2.0"));
    }
    if request
        .language
        .as_ref()
        .is_some_and(|language| language.len() > 32)
    {
        return Err(Error::Invalid("language tag exceeds 32 bytes"));
    }
    match &request.voice {
        Voice::Default if capabilities.default_voice.is_none() => {
            Err(Error::Unsupported("this model has no default voice"))
        }
        Voice::Preset(id) if !capabilities.presets.iter().any(|voice| voice.id == *id) => {
            Err(Error::Unsupported("unknown preset voice"))
        }
        Voice::Reference(_) if !capabilities.reference_voice => {
            Err(Error::Unsupported("this model does not clone voices"))
        }
        Voice::Reference(reference) => validate_reference(reference),
        _ => Ok(()),
    }
}

fn validate_reference(reference: &ReferenceVoice) -> Result<()> {
    if !(8_000..=48_000).contains(&reference.sample_rate)
        || reference.samples.is_empty()
        || reference.samples.len() > reference.sample_rate as usize * 30
        || reference
            .samples
            .iter()
            .any(|sample| !sample.is_finite() || sample.abs() > 1.0)
    {
        return Err(Error::Invalid("invalid reference voice"));
    }
    Ok(())
}
