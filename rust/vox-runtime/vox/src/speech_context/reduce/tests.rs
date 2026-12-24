use serde_json::{json, Value};

use super::{reduce_speech_context, Audio, ReductionError};
use crate::{
    grpc::struct_json,
    speech_context::{
        context::Context,
        observations::{SoundClass, SoundFrame, SoundObservations, SpeakerWindow},
    },
};

const HUMAN_VOICE: &str = "/m/09l8g";
const RESPIRATORY_SOUNDS: &str = "/m/09hlz4";
const SILENCE: &str = "/m/028v0c";

fn window(start_ms: u64, end_ms: u64, emotion: &str, event: &str) -> SpeakerWindow {
    SpeakerWindow {
        start_ms,
        end_ms,
        emotion: emotion.into(),
        event: event.into(),
    }
}

fn class(id: &str, label: &str, ancestors: &[&str]) -> SoundClass {
    SoundClass {
        id: id.into(),
        label: label.into(),
        ancestor_ids: ancestors.iter().map(|id| (*id).into()).collect(),
    }
}

fn frame(start_ms: u64, scores: &[f32]) -> SoundFrame {
    SoundFrame {
        start_ms,
        end_ms: start_ms + 960,
        scores: scores.to_vec(),
    }
}

fn sounds(classes: Vec<SoundClass>, frames: Vec<SoundFrame>) -> SoundObservations {
    SoundObservations { classes, frames }
}

fn audio(duration_ms: u64) -> Audio {
    Audio {
        offset_ms: 0,
        duration_ms,
    }
}

fn wire(context: Context) -> Value {
    struct_json(context.into_wire())
}

fn expected(payload: Value) -> Value {
    wire(serde_json::from_value(payload).unwrap())
}

fn reduced_speaker(windows: &[SpeakerWindow]) -> Result<Value, ReductionError> {
    let context = reduce_speech_context(Some(windows), None, audio(60_000))?;
    Ok(wire(context))
}

fn reduced_sounds(
    observations: &SoundObservations,
    duration_ms: u64,
) -> Result<Value, ReductionError> {
    let context = reduce_speech_context(None, Some(observations), audio(duration_ms))?;
    Ok(wire(context)["sounds"].clone())
}

fn sound_spans(spans: Value) -> Value {
    expected(json!({
        "schema_version": 2, "status": "partial", "unavailable": ["speaker"], "sounds": spans
    }))["sounds"]
        .clone()
}

#[test]
fn speaker_reduction_omits_unknown_and_merges_overlapping_model_windows() {
    let windows = [
        window(0, 2500, "<|SURPRISED|>", "<|Speech|>"),
        window(1000, 3500, "<|SURPRISED|>", "<|Laughter|>"),
        window(2000, 4500, "<|EMO_UNKNOWN|>", "<|Laughter|>"),
    ];

    let payload = reduced_speaker(&windows).unwrap();

    assert_eq!(
        payload["emotions"],
        json!([{"label": "surprised", "start_ms": 0, "end_ms": 3500}])
    );
    assert_eq!(
        payload["vocal"],
        json!([{"label": "laughter", "start_ms": 1000, "end_ms": 4500}])
    );
}

#[test]
fn speaker_reduction_keeps_separate_occurrences_and_known_vocal_taxonomy() {
    let windows = [
        window(0, 1000, "SAD", "Cry"),
        window(2000, 3000, "HAPPY", "Cough"),
    ];

    let payload = reduced_speaker(&windows).unwrap();

    assert_eq!(
        payload["emotions"],
        json!([
            {"label": "sad", "start_ms": 0, "end_ms": 1000},
            {"label": "happy", "start_ms": 2000, "end_ms": 3000},
        ])
    );
    assert_eq!(
        payload["vocal"],
        json!([
            {"label": "crying", "start_ms": 0, "end_ms": 1000},
            {"label": "coughing", "start_ms": 2000, "end_ms": 3000},
        ])
    );
}

#[test]
fn speaker_reduction_rejects_windows_out_of_time_order() {
    let windows = [
        window(100, 200, "SAD", "Speech"),
        window(0, 100, "SAD", "Speech"),
    ];

    assert_eq!(
        reduced_speaker(&windows).err(),
        Some(ReductionError::SpeakerWindowsOutOfOrder)
    );
}

#[test]
fn sound_reduction_filters_voice_and_respiratory_taxonomies_without_allowlisting_sounds() {
    let observations = sounds(
        vec![
            class("/m/speech", "Speech", &[HUMAN_VOICE]),
            class("/m/cough", "Cough", &[RESPIRATORY_SOUNDS]),
            class("/m/dog", "Dog", &["/m/animal"]),
            class("/m/glass", "Breaking glass", &["/m/sounds"]),
        ],
        vec![
            frame(0, &[0.99, 0.98, 0.72, 0.64]),
            frame(480, &[0.99, 0.98, 0.69, 0.61]),
        ],
    );

    assert_eq!(
        reduced_sounds(&observations, 1440).unwrap(),
        sound_spans(json!([
            {"label": "breaking glass", "start_ms": 0, "end_ms": 1440, "score": 0.64},
            {"label": "dog", "start_ms": 0, "end_ms": 1440, "score": 0.72},
        ]))
    );
}

#[test]
fn sound_reduction_excludes_the_voice_respiratory_and_silence_classes_themselves() {
    let observations = sounds(
        vec![
            class(HUMAN_VOICE, "Human voice", &[]),
            class(RESPIRATORY_SOUNDS, "Respiratory sounds", &[]),
            class(SILENCE, "Silence", &[]),
        ],
        vec![frame(0, &[0.9, 0.9, 0.9])],
    );

    assert_eq!(reduced_sounds(&observations, 960).unwrap(), json!([]));
}

#[test]
fn sound_reduction_keeps_non_vocal_human_sounds() {
    let observations = sounds(
        vec![
            class("/m/applause", "Applause", &["/m/human-group-actions"]),
            class("/m/footsteps", "Walk, footsteps", &["/m/human-locomotion"]),
        ],
        vec![frame(0, &[0.5, 0.4])],
    );

    assert_eq!(
        reduced_sounds(&observations, 960).unwrap(),
        sound_spans(json!([
            {"label": "applause", "start_ms": 0, "end_ms": 960, "score": 0.5},
            {"label": "walk, footsteps", "start_ms": 0, "end_ms": 960, "score": 0.4},
        ]))
    );
}

#[test]
fn sound_reduction_removes_explained_ancestor() {
    let observations = sounds(
        vec![
            class("/m/animal", "Animal", &[]),
            class("/m/dog", "Dog", &["/m/animal"]),
            class("/m/bark", "Bark", &["/m/animal", "/m/dog"]),
        ],
        vec![frame(0, &[0.7, 0.8, 0.9])],
    );

    assert_eq!(
        reduced_sounds(&observations, 960).unwrap(),
        sound_spans(json!([{"label": "bark", "start_ms": 0, "end_ms": 960, "score": 0.9}]))
    );
}

#[test]
fn sound_reduction_keeps_an_ancestor_a_descendant_explains_less_than_eighty_percent_of() {
    let observations = sounds(
        vec![
            class("/m/animal", "Animal", &[]),
            class("/m/dog", "Dog", &["/m/animal"]),
        ],
        vec![
            frame(0, &[0.7, 0.0]),
            SoundFrame {
                start_ms: 960,
                end_ms: 1920,
                scores: vec![0.7, 0.0],
            },
            SoundFrame {
                start_ms: 1920,
                end_ms: 2880,
                scores: vec![0.7, 0.0],
            },
            SoundFrame {
                start_ms: 2880,
                end_ms: 3840,
                scores: vec![0.7, 0.9],
            },
        ],
    );

    assert_eq!(
        reduced_sounds(&observations, 3840).unwrap(),
        sound_spans(json!([
            {"label": "animal", "start_ms": 0, "end_ms": 3840, "score": 0.7},
            {"label": "dog", "start_ms": 2880, "end_ms": 3840, "score": 0.9},
        ]))
    );
}

#[test]
fn sound_reduction_requires_repetition_or_one_strong_window() {
    let observations = sounds(
        vec![
            class("/m/repeated", "Repeated", &[]),
            class("/m/weak", "Weak", &[]),
            class("/m/strong", "Strong", &[]),
        ],
        vec![frame(0, &[0.06, 0.07, 0.0]), frame(480, &[0.08, 0.0, 0.24])],
    );

    assert_eq!(
        reduced_sounds(&observations, 1440).unwrap(),
        sound_spans(json!([
            {"label": "repeated", "start_ms": 0, "end_ms": 1440, "score": 0.08},
            {"label": "strong", "start_ms": 480, "end_ms": 1440, "score": 0.24},
        ]))
    );
}

#[test]
fn sound_reduction_keeps_only_the_three_strongest_classes_in_a_frame() {
    let observations = sounds(
        vec![
            class("/m/a", "A", &[]),
            class("/m/b", "B", &[]),
            class("/m/c", "C", &[]),
            class("/m/d", "D", &[]),
        ],
        vec![frame(0, &[0.4, 0.9, 0.6, 0.5])],
    );

    assert_eq!(
        reduced_sounds(&observations, 960).unwrap(),
        sound_spans(json!([
            {"label": "b", "start_ms": 0, "end_ms": 960, "score": 0.9},
            {"label": "c", "start_ms": 0, "end_ms": 960, "score": 0.6},
            {"label": "d", "start_ms": 0, "end_ms": 960, "score": 0.5},
        ]))
    );
}

#[test]
fn sound_reduction_clips_to_the_audio_and_drops_frames_after_it() {
    let observations = sounds(
        vec![class("/m/dog", "Dog", &[])],
        vec![frame(0, &[0.6]), frame(2000, &[0.9])],
    );

    assert_eq!(
        reduced_sounds(&observations, 800).unwrap(),
        sound_spans(json!([{"label": "dog", "start_ms": 0, "end_ms": 800, "score": 0.6}]))
    );
}

#[test]
fn sound_reduction_rejects_malformed_model_output() {
    let short_vector = sounds(
        vec![class("/m/one", "One", &[]), class("/m/two", "Two", &[])],
        vec![frame(0, &[0.4])],
    );
    let not_a_number = sounds(
        vec![class("/m/one", "One", &[])],
        vec![frame(0, &[f32::NAN])],
    );
    let above_one = sounds(vec![class("/m/one", "One", &[])], vec![frame(0, &[1.5])]);
    let unordered = sounds(
        vec![class("/m/one", "One", &[])],
        vec![frame(500, &[0.4]), frame(0, &[0.4])],
    );

    assert_eq!(
        reduced_sounds(&short_vector, 1000).err(),
        Some(ReductionError::ScoreVectorLength { frame: 0 })
    );
    assert_eq!(
        reduced_sounds(&not_a_number, 1000).err(),
        Some(ReductionError::ScoreOutOfRange { frame: 0 })
    );
    assert_eq!(
        reduced_sounds(&above_one, 1000).err(),
        Some(ReductionError::ScoreOutOfRange { frame: 0 })
    );
    assert_eq!(
        reduced_sounds(&unordered, 1000).err(),
        Some(ReductionError::SoundFramesOutOfOrder)
    );
}

#[test]
fn reduction_rounds_scores_and_offsets_spans_into_the_recording() {
    let observations = sounds(
        vec![class("/m/dog", "Dog", &[])],
        vec![frame(0, &[0.234567])],
    );
    let audio = Audio {
        offset_ms: 900,
        duration_ms: 960,
    };

    let context = reduce_speech_context(None, Some(&observations), audio).unwrap();

    assert!(context.valid(900, 1860));
    assert_eq!(
        wire(context)["sounds"],
        sound_spans(json!([{"label": "dog", "start_ms": 900, "end_ms": 1860, "score": 0.2346}]))
    );
}

#[test]
fn reduction_reports_partial_tracks_without_hiding_success() {
    let windows = [window(0, 1000, "HAPPY", "Speech")];

    let context = reduce_speech_context(Some(&windows), None, audio(1000)).unwrap();

    assert!(context.valid(0, 1000));
    assert_eq!(
        wire(context),
        expected(json!({
            "schema_version": 2, "status": "partial", "unavailable": ["sounds"],
            "emotions": [{"label": "happy", "start_ms": 0, "end_ms": 1000}],
            "vocal": [],
        }))
    );
}

#[test]
fn reduction_with_no_track_fails_and_with_both_completes() {
    let failed = reduce_speech_context(None, None, audio(1000)).unwrap();
    let complete =
        reduce_speech_context(Some(&[]), Some(&sounds(vec![], vec![])), audio(1000)).unwrap();

    assert_eq!(
        wire(failed),
        expected(json!({
            "schema_version": 2, "status": "failed", "unavailable": ["speaker", "sounds"],
        }))
    );
    assert_eq!(
        wire(complete),
        expected(json!({
            "schema_version": 2, "status": "complete",
            "emotions": [], "vocal": [], "sounds": [],
        }))
    );
}

#[test]
fn reduction_rejects_empty_audio() {
    assert_eq!(
        reduce_speech_context(None, None, audio(0)).err(),
        Some(ReductionError::EmptyAudio)
    );
}
