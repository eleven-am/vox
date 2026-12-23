//! Protobuf encoding of conversation reply output: the effective synthesis
//! settings a `response.created` event reports, and a client's `params`
//! object carried in a `response.start` command.

use prost_types::{value::Kind, ListValue, Struct, Value};
use vox_tts::GenerationParams;

use super::wire::ConversationResponseOutput;
use crate::synthesis::ReplyOutput;

impl From<ReplyOutput> for ConversationResponseOutput {
    fn from(output: ReplyOutput) -> Self {
        Self {
            model: Some(output.model.into()),
            voice: Some(output.voice),
            language: Some(output.language),
            speed: Some(output.speed),
            params: Some(generation_struct(output.generation)),
        }
    }
}

fn generation_struct(generation: GenerationParams) -> Struct {
    let fields = [
        ("max_new_tokens", generation.max_new_tokens.map(f64::from)),
        ("repetition_penalty", generation.repetition_penalty),
    ];
    Struct {
        fields: fields
            .into_iter()
            .filter_map(|(name, value)| Some((name.to_owned(), number(value?))))
            .collect(),
    }
}

/// Encodes a JSON object as a protobuf `Struct`, with every number as a
/// double. Returns `None` if a number has no double representation.
pub(crate) fn json_struct(object: serde_json::Map<String, serde_json::Value>) -> Option<Struct> {
    let fields = object
        .into_iter()
        .map(|(name, value)| Some((name, json_value(value)?)))
        .collect::<Option<_>>()?;
    Some(Struct { fields })
}

fn json_value(value: serde_json::Value) -> Option<Value> {
    use serde_json::Value as Json;
    let kind = match value {
        Json::Null => Kind::NullValue(0),
        Json::Bool(value) => Kind::BoolValue(value),
        Json::Number(value) => return value.as_f64().map(number),
        Json::String(value) => Kind::StringValue(value),
        Json::Array(values) => Kind::ListValue(ListValue {
            values: values.into_iter().map(json_value).collect::<Option<_>>()?,
        }),
        Json::Object(object) => Kind::StructValue(json_struct(object)?),
    };
    Some(Value { kind: Some(kind) })
}

fn number(value: f64) -> Value {
    Value {
        kind: Some(Kind::NumberValue(value)),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::grpc::struct_json;

    #[test]
    fn effective_output_reports_only_the_overridden_generation_settings() {
        let output = ReplyOutput {
            model: "kokoro-tts:v1.0",
            voice: "af_heart".into(),
            language: "en".into(),
            speed: 1.0,
            generation: GenerationParams {
                max_new_tokens: Some(512),
                repetition_penalty: None,
            },
        };
        let wire = ConversationResponseOutput::from(output);
        assert_eq!(wire.voice.as_deref(), Some("af_heart"));
        assert_eq!(
            struct_json(wire.params.unwrap()),
            json!({"max_new_tokens": 512})
        );
    }

    #[test]
    fn client_params_objects_round_trip_through_a_struct() {
        let params = json!({"max_new_tokens": 512, "nested": {"list": [true, null, "x"]}});
        let serde_json::Value::Object(object) = params.clone() else {
            unreachable!()
        };
        assert_eq!(struct_json(json_struct(object).unwrap()), params);
    }
}
