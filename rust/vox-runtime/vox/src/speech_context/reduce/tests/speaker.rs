use serde_json::json;

use super::*;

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
fn speaker_reduction_rejects_a_window_that_does_not_end_after_it_starts() {
    let windows = [
        window(0, 100, "SAD", "Speech"),
        window(200, 200, "SAD", "Speech"),
    ];

    assert_eq!(
        reduced_speaker(&windows).err(),
        Some(ReductionError::SpeakerWindowWithoutDuration { window: 1 })
    );
}
