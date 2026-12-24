//! `GET /v1/audio/voices`: the preset and saved voices, optionally for one
//! model.

use axum::{
    extract::{rejection::QueryRejection, Query, State},
    Json,
};
use serde::{Deserialize, Serialize};

use crate::{
    http::{ApiError, App},
    voices::Metadata,
};

/// The list query: an optional model to list voices for.
#[derive(Deserialize)]
pub(super) struct ListQuery {
    model: Option<String>,
}

/// The listed voices, as `{"voices": [...]}`.
#[derive(Serialize)]
pub(super) struct ListedVoices {
    voices: Vec<ListedVoice>,
}

#[derive(Serialize)]
struct ListedVoice {
    id: String,
    name: String,
    language: Option<String>,
    gender: Option<String>,
    description: Option<String>,
    is_cloned: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<&'static str>,
}

impl ListedVoice {
    fn from_metadata(voice: Metadata, include_model: bool) -> Self {
        Self {
            id: voice.id,
            name: voice.name,
            language: voice.language,
            gender: voice.gender,
            description: voice.description,
            is_cloned: voice.is_cloned,
            model: include_model.then_some(voice.model),
        }
    }
}

/// Lists voices for the `model` query parameter, or for every model with
/// each voice's model named.
pub(super) async fn list(
    State(app): State<App>,
    query: Result<Query<ListQuery>, QueryRejection>,
) -> Result<Json<ListedVoices>, ApiError> {
    let Query(query) = query.map_err(|_| ApiError::invalid("Invalid voice query"))?;
    let requested = query.model.as_deref().filter(|model| !model.is_empty());
    let voices = app
        .vox
        .list_voices(requested)
        .await?
        .into_iter()
        .map(|voice| ListedVoice::from_metadata(voice, requested.is_none()))
        .collect();
    Ok(Json(ListedVoices { voices }))
}
