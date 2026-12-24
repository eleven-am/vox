use serde_json::json;

use super::*;

const HUMAN_VOICE: &str = "/m/09l8g";
const RESPIRATORY_SOUNDS: &str = "/m/09hlz4";
const SILENCE: &str = "/m/028v0c";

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
        json!([
            {"label": "breaking glass", "start_ms": 0, "end_ms": 1440, "score": 0.64},
            {"label": "dog", "start_ms": 0, "end_ms": 1440, "score": 0.72},
        ])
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
        json!([
            {"label": "applause", "start_ms": 0, "end_ms": 960, "score": 0.5},
            {"label": "walk, footsteps", "start_ms": 0, "end_ms": 960, "score": 0.4},
        ])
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
        json!([{"label": "bark", "start_ms": 0, "end_ms": 960, "score": 0.9}])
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
            frame(960, &[0.7, 0.0]),
            frame(1920, &[0.7, 0.0]),
            frame(2880, &[0.7, 0.9]),
        ],
    );

    assert_eq!(
        reduced_sounds(&observations, 3840).unwrap(),
        json!([
            {"label": "animal", "start_ms": 0, "end_ms": 3840, "score": 0.7},
            {"label": "dog", "start_ms": 2880, "end_ms": 3840, "score": 0.9},
        ])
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
        vec![frame(0, &[0.16, 0.17, 0.0]), frame(480, &[0.18, 0.0, 0.34])],
    );

    assert_eq!(
        reduced_sounds(&observations, 1440).unwrap(),
        json!([
            {"label": "repeated", "start_ms": 0, "end_ms": 1440, "score": 0.18},
            {"label": "strong", "start_ms": 480, "end_ms": 1440, "score": 0.34},
        ])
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
        json!([
            {"label": "b", "start_ms": 0, "end_ms": 960, "score": 0.9},
            {"label": "c", "start_ms": 0, "end_ms": 960, "score": 0.6},
            {"label": "d", "start_ms": 0, "end_ms": 960, "score": 0.5},
        ])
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
        json!([{"label": "dog", "start_ms": 0, "end_ms": 800, "score": 0.6}])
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
fn sound_reduction_rejects_a_frame_that_does_not_end_after_it_starts() {
    let observations = sounds(
        vec![class("/m/dog", "Dog", &[])],
        vec![
            frame(0, &[0.5]),
            SoundFrame {
                start_ms: 960,
                end_ms: 960,
                scores: vec![0.5],
            },
        ],
    );

    assert_eq!(
        reduced_sounds(&observations, 1920).err(),
        Some(ReductionError::SoundFrameWithoutDuration { frame: 1 })
    );
}
