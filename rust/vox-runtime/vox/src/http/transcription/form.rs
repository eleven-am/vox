//! Reading the transcription multipart form.

#[cfg(test)]
mod tests;

use std::fs::File;

use axum::{
    extract::{
        multipart::{Field, MultipartError},
        Multipart,
    },
    http::StatusCode,
};
use tokio::io::AsyncWriteExt;

use super::response::{AudioFormat, TimestampGranularities};
use crate::{
    http::ApiError,
    speech::{Error, RecordingRequest},
};

const SMALL_FIELD_BYTES: usize = 1024;

/// A read transcription form: the recording and how to answer.
pub(super) struct AudioUpload {
    /// The spooled recording and its recognition options.
    pub(super) recording: RecordingRequest,
    /// The response format.
    pub(super) format: AudioFormat,
}

/// Reads the multipart form, spooling the `file` field to a temporary file
/// of at most `limit` bytes. Unknown fields are ignored; a repeated field,
/// a missing or empty file, an invalid value, or `stream=true` is rejected.
pub(super) async fn read_upload(
    mut form: Multipart,
    limit: usize,
) -> Result<AudioUpload, ApiError> {
    let mut file = None;
    let mut model = None;
    let mut format = None;
    let mut language = None;
    let mut timestamps = TimestampGranularities::default();
    let mut speech_context = None;
    let mut temperature = None;
    let mut stream = None;
    while let Some(field) = form.next_field().await.map_err(multipart_error)? {
        let slot = match field.name() {
            Some("file") => {
                if file.is_some() {
                    return Err(duplicate_field());
                }
                file = Some(spool(field, limit).await?);
                continue;
            }
            Some("timestamp_granularities" | "timestamp_granularities[]") => {
                timestamps.add(&small_text(field).await?);
                continue;
            }
            Some("model") => Slot::Text(&mut model),
            Some("response_format") => Slot::Text(&mut format),
            Some("language") => Slot::Text(&mut language),
            Some("speech_context") => Slot::Boolean(&mut speech_context),
            Some("temperature") => Slot::Temperature(&mut temperature),
            Some("stream") => Slot::Boolean(&mut stream),
            _ => continue,
        };
        slot.fill(field).await?;
        if stream == Some(true) {
            return Err(ApiError::invalid(
                "Transcription streaming is not supported on this endpoint",
            ));
        }
    }
    let file = file.ok_or_else(|| ApiError::invalid("An audio file is required"))?;
    let format = match format.as_deref() {
        None | Some("json") => AudioFormat::Json,
        Some("text") => AudioFormat::Text,
        Some("vtt") => AudioFormat::Vtt,
        Some("verbose_json") => AudioFormat::Verbose(timestamps.with_default()),
        _ => {
            return Err(ApiError::invalid(
                "Supported transcription formats are json, text, verbose_json, and vtt",
            ))
        }
    };
    let speech_context = speech_context.unwrap_or(false);
    if matches!(format, AudioFormat::Text | AudioFormat::Vtt) && speech_context {
        return Err(ApiError::invalid(
            "speech_context requires a structured JSON response format",
        ));
    }
    Ok(AudioUpload {
        recording: RecordingRequest {
            file,
            model: model.unwrap_or_default(),
            speech_context,
            word_timestamps: format.timings().words,
            language: language.filter(|value| !value.is_empty()),
            temperature: temperature.unwrap_or_default(),
            format: None,
        },
        format,
    })
}

/// Where a single-valued form field is kept, parsed as it arrives.
enum Slot<'a> {
    Text(&'a mut Option<String>),
    Boolean(&'a mut Option<bool>),
    Temperature(&'a mut Option<f32>),
}

impl Slot<'_> {
    /// Reads `field` into the slot. Fails when the slot is already filled,
    /// before reading the field, or when its value does not parse.
    async fn fill(self, field: Field<'_>) -> Result<(), ApiError> {
        let filled = match &self {
            Self::Text(value) => value.is_some(),
            Self::Boolean(value) => value.is_some(),
            Self::Temperature(value) => value.is_some(),
        };
        if filled {
            return Err(duplicate_field());
        }
        let text = small_text(field).await?;
        match self {
            Self::Text(value) => *value = Some(text),
            Self::Boolean(value) => *value = Some(form_boolean(&text)?),
            Self::Temperature(value) => {
                *value = Some(
                    text.parse()
                        .map_err(|_| ApiError::invalid("Invalid transcription temperature"))?,
                )
            }
        }
        Ok(())
    }
}

fn duplicate_field() -> ApiError {
    ApiError::invalid("Duplicate transcription field")
}

fn form_boolean(value: &str) -> Result<bool, ApiError> {
    match value.to_ascii_lowercase().as_str() {
        "true" | "1" | "on" | "yes" | "y" | "t" => Ok(true),
        "false" | "0" | "off" | "no" | "n" | "f" => Ok(false),
        _ => Err(ApiError::invalid("Expected a boolean form value")),
    }
}

async fn spool(mut field: Field<'_>, limit: usize) -> Result<File, ApiError> {
    let file = tempfile::tempfile().map_err(|_| Error::Internal)?;
    let mut file = tokio::fs::File::from_std(file);
    let mut length: usize = 0;
    while let Some(chunk) = field.chunk().await.map_err(multipart_error)? {
        length = length.saturating_add(chunk.len());
        if length > limit {
            return Err(ApiError::too_large());
        }
        file.write_all(&chunk).await.map_err(|_| Error::Internal)?;
    }
    if length == 0 {
        return Err(ApiError::invalid("An audio file must not be empty"));
    }
    file.flush().await.map_err(|_| Error::Internal)?;
    Ok(file.into_std().await)
}

async fn small_text(mut field: Field<'_>) -> Result<String, ApiError> {
    let mut value = Vec::new();
    while let Some(chunk) = field.chunk().await.map_err(multipart_error)? {
        if value.len().saturating_add(chunk.len()) > SMALL_FIELD_BYTES {
            return Err(ApiError::too_large());
        }
        value.extend_from_slice(&chunk);
    }
    String::from_utf8(value).map_err(|_| ApiError::invalid("Expected UTF-8 form field"))
}

fn multipart_error(error: MultipartError) -> ApiError {
    if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
        ApiError::too_large()
    } else {
        ApiError::invalid("Malformed audio upload")
    }
}
