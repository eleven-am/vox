//! OpenAI's `verbose_json` transcription body.

use serde::Serialize;

use super::response::TimestampGranularities;
use crate::{
    annotation::{Annotation, Entity},
    speech::{sample_milliseconds, DetailedTranscript, PARAKEET_MODEL},
};

/// OpenAI's `verbose_json` transcription body.
#[derive(Serialize)]
pub(super) struct VerboseTranscript<'a> {
    model: &'static str,
    text: &'a str,
    language: Option<&'a str>,
    duration: f64,
    processing_ms: i32,
    #[serde(skip_serializing_if = "Option::is_none")]
    segments: Option<Vec<VerboseSegment<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    words: Option<Vec<VerboseWord<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    speech_context: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    entities: Vec<Entity>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    topics: Vec<String>,
}

impl<'a> VerboseTranscript<'a> {
    /// The verbose body for `transcript`, with the requested timings, the
    /// speech context and the annotation.
    pub(super) fn from_recording(
        transcript: &'a DetailedTranscript,
        timestamps: TimestampGranularities,
        speech_context: Option<serde_json::Value>,
        annotation: Annotation,
    ) -> Self {
        let segments = timestamps.segments.then(|| {
            transcript
                .segments
                .iter()
                .enumerate()
                .map(|(id, segment)| VerboseSegment {
                    id,
                    seek: sample_milliseconds(segment.start_sample),
                    start: sample_seconds(segment.start_sample),
                    end: sample_seconds(segment.end_sample),
                    text: &segment.text,
                    tokens: [],
                    temperature: 0.0,
                    avg_logprob: 0.0,
                    compression_ratio: 0.0,
                    no_speech_prob: 0.0,
                })
                .collect()
        });
        let words = timestamps.words.then(|| {
            transcript
                .segments
                .iter()
                .flat_map(|segment| &segment.words)
                .map(|word| VerboseWord {
                    word: &word.text,
                    start: sample_seconds(word.start_sample),
                    end: sample_seconds(word.end_sample),
                })
                .collect()
        });
        Self {
            model: PARAKEET_MODEL,
            text: &transcript.text,
            language: transcript.language.as_deref(),
            duration: sample_seconds(transcript.duration_samples),
            processing_ms: transcript.processing_ms,
            speech_context,
            segments,
            words,
            entities: annotation.entities,
            topics: annotation.topics,
        }
    }
}

#[derive(Serialize)]
struct VerboseSegment<'a> {
    id: usize,
    seek: i32,
    start: f64,
    end: f64,
    text: &'a str,
    tokens: [i32; 0],
    temperature: f32,
    avg_logprob: f32,
    compression_ratio: f32,
    no_speech_prob: f32,
}

#[derive(Serialize)]
struct VerboseWord<'a> {
    word: &'a str,
    start: f64,
    end: f64,
}

fn sample_seconds(samples: u64) -> f64 {
    f64::from(sample_milliseconds(samples)) / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verbose_result_uses_seconds_for_bounds_and_milliseconds_for_seek() {
        let recording = DetailedTranscript {
            text: "hello".into(),
            language: None,
            duration_samples: 40_000,
            processing_ms: 41,
            segments: vec![vox_stt::TranscriptSegment {
                text: "hello".into(),
                start_sample: 16_000,
                end_sample: 40_000,
                words: vec![vox_stt::TranscriptWord {
                    text: "hello".into(),
                    start_sample: 20_000,
                    end_sample: 24_000,
                }],
            }],
            speech_context: None,
        };
        let payload = serde_json::to_value(VerboseTranscript::from_recording(
            &recording,
            TimestampGranularities {
                specified: true,
                segments: true,
                words: true,
            },
            None,
            Annotation::default(),
        ))
        .unwrap();
        assert_eq!(payload["language"], serde_json::Value::Null);
        assert_eq!(payload["processing_ms"], 41);
        assert_eq!(payload["duration"], 2.5);
        assert_eq!(payload["segments"][0]["seek"], 1000);
        assert_eq!(payload["segments"][0]["start"], 1.0);
        assert_eq!(
            payload["words"],
            serde_json::json!([{"word":"hello","start":1.25,"end":1.5}])
        );
    }
}
