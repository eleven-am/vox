use super::*;

#[test]
fn score_keeps_observed_turn_context_without_counting_a_long_pause_as_an_acoustic_cue() {
    let start = 2_000;
    let end = 34_000;
    assert_eq!(
        score_audio_span(start, end, end + 1_600),
        start..end + 1_600
    );
    assert_eq!(
        score_audio_span(start, end, end + 6_400),
        start..end + 3_200
    );
    let long_end = 12 * u64::from(SAMPLE_RATE);
    let score_end = long_end + 3_200;
    assert_eq!(
        score_audio_span(start, long_end, long_end + 8_000),
        score_end - crate::smart_turn::AUDIO_LIMIT as u64..score_end,
    );
}

#[test]
fn pause_history_excludes_overlap_from_finalized_voiced_audio() {
    let mut history = PauseHistory::default();
    history.observe_voice(100, 1_000);
    history.observe_voice(500, 1_300);
    history.observe_resumption(4_000);
    history.observe_voice(5_300, 6_300);
    history.observe_voice(5_300, 6_000);
    assert_eq!(history.voiced_samples, 2_200);
    assert_eq!(history.resumed_pauses, 1);
    assert_eq!(history.resumed_pause_samples, 4_000);
}
