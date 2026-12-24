//! SenseVoice's emotion and audio-event tags, read from the engine's result.

use serde::Deserialize;

use crate::speech_context::model_error::ModelError;

/// The tags of one decoded window, without SenseVoice's `<|` `|>` wrapping.
#[derive(Debug, PartialEq)]
pub(super) struct Tags {
    pub(super) emotion: String,
    pub(super) event: String,
}

#[derive(Deserialize)]
struct EngineResult {
    emotion: String,
    event: String,
}

/// Reads the `emotion` and `event` fields of an engine result JSON, failing
/// when either is missing or empty.
pub(super) fn parse(json: &str) -> Result<Tags, ModelError> {
    let result: EngineResult = serde_json::from_str(json)
        .map_err(|error| ModelError::Invalid(format!("SenseVoice result: {error}")))?;
    Ok(Tags {
        emotion: tag_value("emotion", &result.emotion)?,
        event: tag_value("event", &result.event)?,
    })
}

fn tag_value(field: &str, raw: &str) -> Result<String, ModelError> {
    let value = raw
        .strip_prefix("<|")
        .and_then(|inner| inner.strip_suffix("|>"))
        .unwrap_or(raw);
    if value.is_empty() {
        Err(ModelError::Invalid(format!(
            "SenseVoice result {field} is empty"
        )))
    } else {
        Ok(value.to_owned())
    }
}
