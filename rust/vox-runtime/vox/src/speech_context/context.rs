//! The speech context of one turn or recording, converted to its protobuf
//! form.

use serde_json::{json, Map, Value};

use crate::grpc::json_struct;

const SCHEMA_VERSION: u32 = 2;

/// The speech context for one turn or recording; a track that was not
/// analysed is `None` and is reported unavailable.
pub(crate) struct Context {
    emotions: Option<Vec<Span>>,
    vocal: Option<Vec<Span>>,
    sounds: Option<Vec<Span>>,
}

/// One labelled stretch of the analysed audio; sound spans carry a score.
pub(super) struct Span {
    pub(super) label: String,
    pub(super) start_ms: u64,
    pub(super) end_ms: u64,
    pub(super) score: Option<f64>,
}

impl Context {
    /// The context reported when analysis failed or missed its deadline.
    pub(crate) fn failed() -> Self {
        Self::from_tracks(None, None)
    }

    /// The context of the tracks that were analysed: `speaker` holds the
    /// emotion and vocal spans, `sounds` the sound spans.
    pub(super) fn from_tracks(
        speaker: Option<(Vec<Span>, Vec<Span>)>,
        sounds: Option<Vec<Span>>,
    ) -> Self {
        let (emotions, vocal) = speaker.unzip();
        Self {
            emotions,
            vocal,
            sounds,
        }
    }

    /// The context as the protobuf struct clients receive: its status is
    /// `complete` with every track, `failed` with none and `partial`
    /// otherwise, and `unavailable` names the missing tracks.
    pub(crate) fn into_wire(self) -> prost_types::Struct {
        let unavailable: Vec<&str> = [
            ("speaker", self.emotions.is_none()),
            ("sounds", self.sounds.is_none()),
        ]
        .into_iter()
        .filter_map(|(track, missing)| missing.then_some(track))
        .collect();
        let status = match unavailable.len() {
            0 => "complete",
            2 => "failed",
            _ => "partial",
        };
        let mut fields = Map::new();
        fields.insert("schema_version".into(), json!(SCHEMA_VERSION));
        fields.insert("status".into(), json!(status));
        for (name, spans) in [
            ("emotions", self.emotions),
            ("vocal", self.vocal),
            ("sounds", self.sounds),
        ] {
            if let Some(spans) = spans {
                fields.insert(
                    name.into(),
                    spans.into_iter().map(Span::into_json).collect(),
                );
            }
        }
        if !unavailable.is_empty() {
            fields.insert("unavailable".into(), json!(unavailable));
        }
        json_struct(fields).expect("every context number is a double")
    }
}

impl Span {
    fn into_json(self) -> Value {
        let mut fields = Map::new();
        fields.insert("label".into(), json!(self.label));
        fields.insert("start_ms".into(), json!(self.start_ms));
        fields.insert("end_ms".into(), json!(self.end_ms));
        if let Some(score) = self.score {
            fields.insert("score".into(), json!(score));
        }
        Value::Object(fields)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::grpc::struct_json;

    fn span(label: &str, start_ms: u64, end_ms: u64, score: Option<f64>) -> Span {
        Span {
            label: label.into(),
            start_ms,
            end_ms,
            score,
        }
    }

    #[test]
    fn a_missing_track_makes_the_context_partial_and_unavailable() {
        let context = Context::from_tracks(
            Some((vec![span("happy", 1050, 1400, None)], Vec::new())),
            None,
        );
        assert_eq!(
            struct_json(context.into_wire()),
            json!({
                "schema_version": 2, "status": "partial", "unavailable": ["sounds"],
                "emotions": [{"label": "happy", "start_ms": 1050, "end_ms": 1400}],
                "vocal": []
            })
        );
    }

    #[test]
    fn both_tracks_make_it_complete_and_neither_makes_it_failed() {
        let complete = Context::from_tracks(
            Some((Vec::new(), Vec::new())),
            Some(vec![span("Siren", 0, 500, Some(0.5))]),
        );
        let payload = struct_json(complete.into_wire());
        assert_eq!(payload["status"], "complete");
        assert_eq!(payload["sounds"][0]["score"], 0.5);
        assert!(payload.get("unavailable").is_none());
        assert_eq!(
            struct_json(Context::from_tracks(None, None).into_wire()),
            struct_json(Context::failed().into_wire())
        );
    }
}
