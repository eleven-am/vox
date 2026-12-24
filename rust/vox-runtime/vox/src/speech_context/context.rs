//! The speech context of one turn or recording, converted to its protobuf
//! form.

/// The speech context for one turn or recording.
pub(crate) struct Context {
    schema_version: u32,
    status: Status,
    emotions: Option<Vec<Span>>,
    vocal: Option<Vec<Span>>,
    sounds: Option<Vec<Span>>,
    unavailable: Vec<Track>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Status {
    Complete,
    Partial,
    Failed,
}

impl Status {
    fn for_tracks(speaker: bool, sounds: bool) -> Self {
        match (speaker, sounds) {
            (true, true) => Self::Complete,
            (false, false) => Self::Failed,
            _ => Self::Partial,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Track {
    Speaker,
    Sounds,
}

/// One labelled stretch of the analysed audio; sound spans carry a score.
pub(super) struct Span {
    pub(super) label: String,
    pub(super) start_ms: u64,
    pub(super) end_ms: u64,
    pub(super) score: Option<f32>,
}

impl Context {
    /// The context reported when analysis failed or missed its deadline.
    pub(crate) fn failed() -> Self {
        Self {
            schema_version: 2,
            status: Status::Failed,
            emotions: None,
            vocal: None,
            sounds: None,
            unavailable: vec![Track::Speaker, Track::Sounds],
        }
    }

    /// The context of the tracks that were analysed: `speaker` holds the
    /// emotion and vocal spans, `sounds` the sound spans; a missing track is
    /// reported unavailable and the status follows from which are missing.
    pub(super) fn from_tracks(
        speaker: Option<(Vec<Span>, Vec<Span>)>,
        sounds: Option<Vec<Span>>,
    ) -> Self {
        let mut unavailable = Vec::new();
        if speaker.is_none() {
            unavailable.push(Track::Speaker);
        }
        if sounds.is_none() {
            unavailable.push(Track::Sounds);
        }
        let (emotions, vocal) = speaker.unzip();
        Self {
            schema_version: 2,
            status: Status::for_tracks(emotions.is_some(), sounds.is_some()),
            emotions,
            vocal,
            sounds,
            unavailable,
        }
    }

    /// The context as the protobuf struct clients receive.
    pub(crate) fn into_wire(self) -> prost_types::Struct {
        let mut fields = prost_types::Struct::default();
        fields
            .fields
            .insert("schema_version".into(), number(self.schema_version as f64));
        fields.fields.insert(
            "status".into(),
            string(match self.status {
                Status::Complete => "complete",
                Status::Partial => "partial",
                Status::Failed => "failed",
            }),
        );
        for (name, spans) in [
            ("emotions", self.emotions),
            ("vocal", self.vocal),
            ("sounds", self.sounds),
        ] {
            if let Some(spans) = spans {
                fields
                    .fields
                    .insert(name.into(), list(spans.into_iter().map(Span::into_wire)));
            }
        }
        if !self.unavailable.is_empty() {
            fields.fields.insert(
                "unavailable".into(),
                list(self.unavailable.into_iter().map(|track| {
                    string(match track {
                        Track::Speaker => "speaker",
                        Track::Sounds => "sounds",
                    })
                })),
            );
        }
        fields
    }
}

impl Span {
    fn into_wire(self) -> prost_types::Value {
        let mut fields = prost_types::Struct::default();
        fields.fields.insert("label".into(), string(self.label));
        fields
            .fields
            .insert("start_ms".into(), number(self.start_ms as f64));
        fields
            .fields
            .insert("end_ms".into(), number(self.end_ms as f64));
        if let Some(score) = self.score {
            fields
                .fields
                .insert("score".into(), number(f64::from(score)));
        }
        value(prost_types::value::Kind::StructValue(fields))
    }
}

fn value(kind: prost_types::value::Kind) -> prost_types::Value {
    prost_types::Value { kind: Some(kind) }
}

fn string(s: impl Into<String>) -> prost_types::Value {
    value(prost_types::value::Kind::StringValue(s.into()))
}

fn number(n: f64) -> prost_types::Value {
    value(prost_types::value::Kind::NumberValue(n))
}

fn list(values: impl Iterator<Item = prost_types::Value>) -> prost_types::Value {
    value(prost_types::value::Kind::ListValue(
        prost_types::ListValue {
            values: values.collect(),
        },
    ))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::grpc::struct_json;

    fn span(label: &str, start_ms: u64, end_ms: u64, score: Option<f32>) -> Span {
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
