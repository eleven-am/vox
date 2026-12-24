use serde_json::json;

use super::*;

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

    assert_eq!(
        wire(context)["sounds"],
        sound_spans(json!([{"label": "dog", "start_ms": 900, "end_ms": 1860, "score": 0.2346}]))
    );
}

#[test]
fn reduction_reports_partial_tracks_without_hiding_success() {
    let windows = [window(0, 1000, "HAPPY", "Speech")];

    let context = reduce_speech_context(Some(&windows), None, audio(1000)).unwrap();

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
