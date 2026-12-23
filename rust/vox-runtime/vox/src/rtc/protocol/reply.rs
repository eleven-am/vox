//! Reading reply commands, which may nest their fields under `response`.

use serde::Deserialize;
use serde_json::Value;

use super::{invalid, parse};
use crate::{conversation::Error, grpc::wire};

/// A reply command payload: the nested `response` object, then the root.
pub(super) struct Reply<'a> {
    nested: Option<&'a Value>,
    root: &'a Value,
}

impl<'a> Reply<'a> {
    /// Reads the reply fields of the command payload `root`.
    pub(super) fn new(root: &'a Value) -> Self {
        Self {
            nested: root.get("response").filter(|value| value.is_object()),
            root,
        }
    }

    fn envelopes(&self) -> impl Iterator<Item = &'a Value> {
        self.nested.into_iter().chain([self.root])
    }

    /// The trimmed generation id, preferring the nested envelope and the
    /// canonical spelling within each.
    pub(super) fn generation_id(&self) -> Result<String, Error> {
        let value = self.envelopes().find_map(|payload| {
            reply_id(payload, "generation_id", "generationId").filter(|value| !value.is_null())
        });
        Ok(reply_string(value)?.trim().to_owned())
    }

    /// The generation this reply replaces, preferring the root envelope.
    pub(super) fn supersedes_generation_id(&self) -> Result<String, Error> {
        let value = [Some(self.root), self.nested]
            .into_iter()
            .flatten()
            .find_map(|payload| {
                reply_id(
                    payload,
                    "supersedes_generation_id",
                    "supersedesGenerationId",
                )
            });
        reply_string(value)
    }

    /// The reply text under the first of `keys` present.
    pub(super) fn text(&self, keys: [&str; 2]) -> Result<String, Error> {
        let value = self.envelopes().find_map(|payload| {
            keys.into_iter()
                .find_map(|key| payload.get(key).filter(|value| !value.is_null()))
        });
        reply_string(value)
    }

    /// The reply's interruption switch; an explicit `null` disables it.
    pub(super) fn allow_interruptions(&self) -> Result<Option<bool>, Error> {
        match self
            .envelopes()
            .find_map(|payload| payload.get("allow_interruptions"))
        {
            None => Ok(None),
            Some(Value::Null) => Ok(Some(false)),
            Some(value) => value
                .as_bool()
                .map(Some)
                .ok_or_else(|| invalid("Expected a boolean allow_interruptions")),
        }
    }

    /// The requested reply output, or `None` when absent or `null`.
    pub(super) fn output(&self) -> Result<Option<wire::ConversationResponseOutput>, Error> {
        self.envelopes()
            .find_map(|payload| payload.get("output"))
            .filter(|value| !value.is_null())
            .map(|value| parse::<Output>(value.clone())?.wire())
            .transpose()
    }
}

fn reply_id<'a>(payload: &'a Value, canonical: &str, alias: &str) -> Option<&'a Value> {
    payload.get(canonical).or_else(|| payload.get(alias))
}

fn reply_string(value: Option<&Value>) -> Result<String, Error> {
    match value {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(value)) => Ok(value.clone()),
        Some(_) => Err(invalid(
            "Expected reply text and generation IDs to be strings",
        )),
    }
}
#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct Output {
    model: Option<String>,
    voice: Option<String>,
    language: Option<String>,
    speed: Option<f32>,
    params: Option<serde_json::Map<String, Value>>,
}

impl Output {
    fn wire(self) -> Result<wire::ConversationResponseOutput, Error> {
        let params = self
            .params
            .map(|params| {
                crate::grpc::json_struct(params)
                    .ok_or_else(|| invalid("Invalid conversation payload"))
            })
            .transpose()?;
        Ok(wire::ConversationResponseOutput {
            model: self.model,
            voice: self.voice,
            language: self.language,
            speed: self.speed,
            params,
        })
    }
}
