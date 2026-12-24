use super::{tags, windowing::window_ranges, SpeakerModel};
use crate::speech_context::{
    cancellation::Cancellation,
    model_error::ModelError,
    model_fixtures::{model_dir, models_dir, read_clip},
    sample_time::sample_ms,
};

fn spans(length: usize) -> Vec<(u64, u64)> {
    window_ranges(length)
        .into_iter()
        .map(|range| (sample_ms(range.start), sample_ms(range.end)))
        .collect()
}

#[test]
fn windows_over_a_7_3_second_input_match_the_python_worker() {
    assert_eq!(
        spans(116_800),
        [
            (0, 2500),
            (1000, 3500),
            (2000, 4500),
            (3000, 5500),
            (4000, 6500),
            (5000, 7300)
        ]
    );
}

#[test]
fn the_window_reaching_the_end_is_the_last_and_is_cut_short() {
    assert_eq!(spans(40_000), [(0, 2500)]);
    assert_eq!(spans(40_001), [(0, 2500), (1000, 2500)]);
    assert_eq!(spans(56_000), [(0, 2500), (1000, 3500)]);
}

#[test]
fn no_samples_give_no_windows() {
    assert!(window_ranges(0).is_empty());
}

#[test]
fn a_recording_too_short_to_span_a_millisecond_gives_no_windows() {
    assert!(window_ranges(1).is_empty());
    assert!(window_ranges(8).is_empty());
    assert_eq!(spans(9), [(0, 1)]);
}

#[test]
fn half_milliseconds_round_to_even_like_python() {
    assert_eq!(sample_ms(112_008), 7000);
    assert_eq!(sample_ms(24), 2);
    assert_eq!(sample_ms(8), 0);
}

#[test]
fn wrapped_tags_lose_their_wrapping() {
    let tags = tags::parse(
        r#"{"text":"hi","lang":"<|en|>","emotion":"<|HAPPY|>","event":"<|Laughter|>"}"#,
    )
    .unwrap();
    assert_eq!(
        (tags.emotion.as_str(), tags.event.as_str()),
        ("HAPPY", "Laughter")
    );
}

#[test]
fn bare_tags_are_kept_as_they_are() {
    let tags = tags::parse(r#"{"emotion":"EMO_UNKNOWN","event":"Speech"}"#).unwrap();
    assert_eq!(
        (tags.emotion.as_str(), tags.event.as_str()),
        ("EMO_UNKNOWN", "Speech")
    );
}

#[test]
fn a_result_without_an_event_is_invalid() {
    assert!(matches!(
        tags::parse(r#"{"emotion":"<|HAPPY|>"}"#),
        Err(ModelError::Invalid(_))
    ));
}

#[test]
fn an_empty_tag_is_invalid() {
    assert!(matches!(
        tags::parse(r#"{"emotion":"<||>","event":"<|Speech|>"}"#),
        Err(ModelError::Invalid(_))
    ));
}

#[test]
fn loading_from_a_directory_without_the_model_names_the_missing_file() {
    let empty = tempfile::tempdir().unwrap();
    assert!(matches!(
        SpeakerModel::load(empty.path(), 1),
        Err(ModelError::MissingFile(path)) if path.ends_with("model.int8.onnx")
    ));
}

#[test]
#[ignore = "requires VOX_CONTEXT_MODELS"]
fn a_speech_clip_is_tagged_window_by_window() {
    let models = models_dir();
    let model = SpeakerModel::load(&model_dir(&models, "sense-voice"), 3).unwrap();
    let clip = read_clip(&models, "sense/en.wav");
    let windows = model.windows(&clip, &Cancellation::default()).unwrap();

    assert_eq!(windows.len(), 6);
    assert_eq!((windows[0].start_ms, windows[0].end_ms), (0, 2500));
    assert_eq!((windows[5].start_ms, windows[5].end_ms), (5000, 7152));
    assert!(
        windows.iter().any(|window| window.event == "Speech"),
        "{windows:?}"
    );
    assert!(windows.iter().all(|window| !window.emotion.contains("<|")));
}

#[test]
#[ignore = "requires VOX_CONTEXT_MODELS"]
fn a_7_3_second_input_has_the_python_window_timings() {
    let models = models_dir();
    let model = SpeakerModel::load(&model_dir(&models, "sense-voice"), 3).unwrap();
    let mut clip = read_clip(&models, "sense/en.wav");
    clip.resize(116_800, 0.0);
    let timings: Vec<_> = model
        .windows(&clip, &Cancellation::default())
        .unwrap()
        .iter()
        .map(|window| (window.start_ms, window.end_ms))
        .collect();

    assert_eq!(
        timings,
        [
            (0, 2500),
            (1000, 3500),
            (2000, 4500),
            (3000, 5500),
            (4000, 6500),
            (5000, 7300)
        ]
    );
}

#[test]
#[ignore = "requires VOX_CONTEXT_MODELS"]
fn a_window_too_short_to_tag_does_not_fail_the_track() {
    let models = models_dir();
    let model = SpeakerModel::load(&model_dir(&models, "sense-voice"), 3).unwrap();
    let clip = read_clip(&models, "sense/en.wav");
    for samples in [800, 4_800] {
        let windows = model
            .windows(&clip[..samples], &Cancellation::default())
            .unwrap_or_else(|error| panic!("{samples} samples: {error}"));
        assert_eq!(windows.len(), 1, "{samples} samples");
    }
}

#[test]
#[ignore = "requires VOX_CONTEXT_MODELS"]
fn a_cancelled_analysis_stops_before_tagging() {
    let models = models_dir();
    let model = SpeakerModel::load(&model_dir(&models, "sense-voice"), 3).unwrap();
    let cancellation = Cancellation::default();
    cancellation.cancel();
    assert!(matches!(
        model.windows(&read_clip(&models, "sense/en.wav"), &cancellation),
        Err(ModelError::Cancelled)
    ));
}
