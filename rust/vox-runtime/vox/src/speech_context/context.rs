//! The speech context a worker reports, validated against the analyzed
//! audio and converted to its protobuf form.

use serde::Deserialize;

const MAX_LABEL_BYTES: usize = 96;

/// The worker's speech context for one turn or recording.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Context {
    schema_version: u32,
    status: Status,
    emotions: Option<Vec<Span>>,
    vocal: Option<Vec<Span>>,
    sounds: Option<Vec<Span>>,
    #[serde(default)]
    unavailable: Vec<Track>,
}

#[derive(Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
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

#[derive(Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Track {
    Speaker,
    Sounds,
}

/// One labelled stretch of the analysed audio; sound spans carry a score.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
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

    /// Whether the context is consistent with its status and every span lies
    /// within the analyzed audio from `start_ms` to `end_ms`.
    pub(super) fn valid(&self, start_ms: u64, end_ms: u64) -> bool {
        let speaker = !self.unavailable.contains(&Track::Speaker);
        let sounds = !self.unavailable.contains(&Track::Sounds);
        self.schema_version == 2
            && self.status == Status::for_tracks(speaker, sounds)
            && self.unavailable.len() == usize::from(!speaker) + usize::from(!sounds)
            && self.emotions.is_some() == speaker
            && self.vocal.is_some() == speaker
            && self.sounds.is_some() == sounds
            && [
                (&self.emotions, false),
                (&self.vocal, false),
                (&self.sounds, true),
            ]
            .into_iter()
            .all(|(track, scores)| {
                track
                    .iter()
                    .flatten()
                    .all(|span| span.valid(start_ms, end_ms, scores))
            })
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
    fn valid(&self, start_ms: u64, end_ms: u64, scores: bool) -> bool {
        !self.label.trim().is_empty()
            && self.label.len() <= MAX_LABEL_BYTES
            && self.start_ms >= start_ms
            && self.end_ms > self.start_ms
            && self.end_ms <= end_ms
            && if scores {
                self.score.is_some_and(|score| (0.0..=1.0).contains(&score))
            } else {
                self.score.is_none()
            }
    }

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

    #[test]
    fn preserves_real_partial_context_and_rejects_mismatched_metadata() {
        let payload = json!({
            "schema_version": 2, "status": "partial", "unavailable": ["sounds"],
            "emotions": [{"label": "happy", "start_ms": 1050, "end_ms": 1400}],
            "vocal": []
        });
        let context: Context = serde_json::from_value(payload.clone()).unwrap();
        assert!(context.valid(1000, 1500));
        assert!(!context.valid(1100, 1500));
        assert_eq!(struct_json(context.into_wire()), payload);
        let mut malformed = payload;
        malformed["status"] = json!("complete");
        let context: Context = serde_json::from_value(malformed).unwrap();
        assert!(!context.valid(1000, 1500));
    }
}
