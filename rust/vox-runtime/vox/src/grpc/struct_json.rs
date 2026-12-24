//! Protobuf `Struct` values read back as JSON.

/// Converts a protobuf `Struct` into the equivalent JSON value.
pub(crate) fn struct_json(value: prost_types::Struct) -> serde_json::Value {
    serde_json::Value::Object(struct_json_map(value))
}

/// Converts a protobuf `Struct` into the equivalent JSON object.
pub(crate) fn struct_json_map(
    value: prost_types::Struct,
) -> serde_json::Map<String, serde_json::Value> {
    value
        .fields
        .into_iter()
        .map(|(key, value)| (key, value_json(value)))
        .collect()
}

fn value_json(value: prost_types::Value) -> serde_json::Value {
    use prost_types::value::Kind;
    match value.kind {
        Some(Kind::StringValue(value)) => serde_json::Value::String(value),
        Some(Kind::NumberValue(value))
            if value.fract() == 0.0 && value >= 0.0 && value <= u32::MAX as f64 =>
        {
            serde_json::Value::Number((value as u32).into())
        }
        Some(Kind::NumberValue(value)) => serde_json::json!(value),
        Some(Kind::BoolValue(value)) => serde_json::Value::Bool(value),
        Some(Kind::StructValue(value)) => struct_json(value),
        Some(Kind::ListValue(value)) => {
            serde_json::Value::Array(value.values.into_iter().map(value_json).collect())
        }
        _ => serde_json::Value::Null,
    }
}
