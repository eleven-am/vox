use axum::http::StatusCode;
use vox_stt::{TranscriptSegment, TranscriptWord};

use super::{render_transcript as render, SAMPLES_PER_MS};

fn word(text: &str, start_ms: u64, end_ms: u64) -> TranscriptWord {
    TranscriptWord {
        text: text.into(),
        start_sample: start_ms * SAMPLES_PER_MS,
        end_sample: end_ms * SAMPLES_PER_MS,
    }
}

fn segment(words: Vec<TranscriptWord>) -> TranscriptSegment {
    TranscriptSegment {
        text: words
            .iter()
            .map(|word| word.text.as_str())
            .collect::<Vec<_>>()
            .join(" "),
        start_sample: words.first().map_or(0, |word| word.start_sample),
        end_sample: words.last().map_or(0, |word| word.end_sample),
        words,
    }
}

#[test]
fn empty_transcript_has_only_the_header() {
    assert_eq!(render(&[]).unwrap(), "WEBVTT\n\n");
    let blank = TranscriptSegment {
        text: " \r\n\t ".into(),
        ..segment(vec![])
    };
    assert_eq!(render(&[blank]).unwrap(), "WEBVTT\n\n");
}

#[test]
fn missing_word_timings_fail_even_after_a_timed_segment() {
    let timed = segment(vec![word("First.", 0, 500)]);
    let untimed = TranscriptSegment {
        text: "Second.".into(),
        start_sample: 1000 * SAMPLES_PER_MS,
        end_sample: 1500 * SAMPLES_PER_MS,
        words: vec![],
    };
    let error = render(&[timed, untimed]).unwrap_err();
    assert_eq!(error.status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(
        format!("{error:?}").contains("WebVTT requires word timings"),
        "input: untimed second segment, got {error:?}, want a missing word timings error"
    );
}

#[test]
fn uses_file_relative_word_bounds_across_window_seams() {
    let mut first = segment(vec![word("First.", 1_250, 1_725)]);
    first.start_sample = 0;
    first.end_sample = 2_000 * SAMPLES_PER_MS;
    let second = segment(vec![word("Second.", 2_050, 2_375)]);
    assert_eq!(
        render(&[first, second]).unwrap(),
        concat!(
            "WEBVTT\n\n",
            "00:00:01.250 --> 00:00:02.375\nFirst. Second.\n\n",
        ),
    );
}

#[test]
fn timestamps_always_show_hours_including_at_minute_rollover() {
    let first = segment(vec![word("Zero.", 0, 1)]);
    let minute = segment(vec![word("Minute.", 59_999, 60_000)]);
    let hour = segment(vec![word("Hour.", 3_600_000, 3_600_001)]);
    assert_eq!(
        render(&[first, minute, hour]).unwrap(),
        concat!(
            "WEBVTT\n\n",
            "00:00:00.000 --> 00:00:00.001\nZero.\n\n",
            "00:00:59.999 --> 00:01:00.000\nMinute.\n\n",
            "01:00:00.000 --> 01:00:00.001\nHour.\n\n",
        ),
    );
}

#[test]
fn fractional_milliseconds_floor_like_verbose_json() {
    let mut tiny = word("One.", 0, 2);
    tiny.start_sample = SAMPLES_PER_MS / 2;
    tiny.end_sample -= 1;
    assert_eq!(
        render(&[segment(vec![tiny])]).unwrap(),
        "WEBVTT\n\n00:00:00.000 --> 00:00:00.001\nOne.\n\n"
    );
}

#[test]
fn splits_only_when_the_silent_gap_exceeds_one_second() {
    let words = [
        word("One", 1_250, 1_500),
        word("two", 2_500, 2_750),
        word("three.", 3_751, 4_000),
    ];
    assert_eq!(
        render(&[segment(words.to_vec())]).unwrap(),
        concat!(
            "WEBVTT\n\n",
            "00:00:01.250 --> 00:00:02.750\nOne two\n\n",
            "00:00:03.751 --> 00:00:04.000\nthree.\n\n",
        ),
    );

    let mut fractional_gap = words;
    fractional_gap[2].start_sample = 3_750 * SAMPLES_PER_MS + 1;
    assert_eq!(
        render(&[segment(fractional_gap.to_vec())]).unwrap(),
        concat!(
            "WEBVTT\n\n",
            "00:00:01.250 --> 00:00:02.750\nOne two\n\n",
            "00:00:03.750 --> 00:00:04.000\nthree.\n\n",
        ),
    );
}

#[test]
fn wraps_at_42_unicode_scalars_and_two_lines() {
    let accented = "é".repeat(40);
    let ideographs = "界".repeat(42);
    let utterance = segment(vec![
        word(&accented, 0, 250),
        word("猫", 250, 500),
        word(&ideographs, 500, 750),
        word("End.", 750, 1_000),
    ]);
    assert_eq!(
        render(&[utterance]).unwrap(),
        format!(
            "WEBVTT\n\n00:00:00.000 --> 00:00:00.750\n{accented} 猫\n{ideographs}\n\n\
             00:00:00.750 --> 00:00:01.000\nEnd.\n\n"
        ),
    );
}

#[test]
fn oversized_word_stays_unbroken_on_its_own_line() {
    let oversized = "界".repeat(43);
    let utterance = segment(vec![
        word("Before", 0, 250),
        word(&oversized, 250, 750),
        word("after", 750, 1_000),
    ]);
    assert_eq!(
        render(&[utterance]).unwrap(),
        format!(
            "WEBVTT\n\n00:00:00.000 --> 00:00:00.750\nBefore\n{oversized}\n\n\
             00:00:00.750 --> 00:00:01.000\nafter\n\n"
        ),
    );
}

#[test]
fn splits_at_seven_seconds_and_isolates_an_overlong_word() {
    let utterance = segment(vec![
        word("Exactly", 0, 6_000),
        word("seven", 6_000, 7_000),
        word("seconds?", 7_000, 7_250),
        word("Ooooooverlong.", 7_250, 14_251),
        word("After.", 14_251, 14_500),
    ]);
    assert_eq!(
        render(&[utterance]).unwrap(),
        concat!(
            "WEBVTT\n\n",
            "00:00:00.000 --> 00:00:07.000\nExactly seven\n\n",
            "00:00:07.000 --> 00:00:07.250\nseconds?\n\n",
            "00:00:07.250 --> 00:00:14.251\nOoooooverlong.\n\n",
            "00:00:14.251 --> 00:00:14.500\nAfter.\n\n",
        ),
    );
}

#[test]
fn escapes_markup_collapses_blank_lines_and_replaces_timing_arrows() {
    let utterance = segment(vec![
        word(" <c>\r\n\r\nعربي ", 0, 500),
        word("&", 500, 750),
        word("-->", 750, 1_000),
        word("</c>", 1_000, 1_250),
    ]);
    assert_eq!(
        render(&[utterance]).unwrap(),
        "WEBVTT\n\n00:00:00.000 --> 00:00:01.250\n&lt;c&gt; عربي &amp; -> &lt;/c&gt;\n\n",
    );
}

#[test]
fn wrapping_counts_the_displayed_arrow() {
    let prefix = "a".repeat(39);
    let utterance = segment(vec![word(&prefix, 0, 100), word("-->", 100, 200)]);
    assert_eq!(
        render(&[utterance]).unwrap(),
        format!("WEBVTT\n\n00:00:00.000 --> 00:00:00.200\n{prefix} ->\n\n")
    );
}

#[test]
fn a_cue_without_a_positive_millisecond_duration_is_refused() {
    let mut tiny = word("Tiny", 50, 50);
    tiny.end_sample += 1;
    let error = render(&[segment(vec![tiny])]).unwrap_err();
    assert_eq!(error.status, StatusCode::INTERNAL_SERVER_ERROR);
}

#[test]
fn a_long_pause_across_a_seam_is_left_clear() {
    let first = segment(vec![word("First.", 100, 250)]);
    let second = segment(vec![word("Second.", 1500, 1700)]);
    assert_eq!(
        render(&[first, second]).unwrap(),
        concat!(
            "WEBVTT\n\n",
            "00:00:00.100 --> 00:00:00.250\nFirst.\n\n",
            "00:00:01.500 --> 00:00:01.700\nSecond.\n\n"
        )
    );
}

#[test]
fn any_hyphen_run_before_a_greater_than_sign_yields_one_safe_arrow() {
    for input in ["->", "-->", "--->", "---->", "----->"] {
        let utterance = segment(vec![word(input, 0, 100)]);
        assert_eq!(
            render(&[utterance]).unwrap(),
            "WEBVTT\n\n00:00:00.000 --> 00:00:00.100\n->\n\n",
            "input {input:?}"
        );
    }
}

#[test]
fn only_arrows_keep_a_literal_greater_than_sign() {
    let input = "->> ----> & > - >";
    let utterance = segment(vec![word(input, 0, 100)]);
    assert_eq!(
        render(&[utterance]).unwrap(),
        "WEBVTT\n\n00:00:00.000 --> 00:00:00.100\n->&gt; -> &amp; &gt; - &gt;\n\n",
        "input {input:?}"
    );
}

#[test]
fn line_budget_counts_displayed_scalars_before_entity_escaping() {
    let prefix = "é".repeat(38);
    let utterance = segment(vec![
        word(&prefix, 0, 100),
        word("&<>", 100, 200),
        word("Next", 200, 300),
    ]);
    assert_eq!(
        render(&[utterance]).unwrap(),
        format!("WEBVTT\n\n00:00:00.000 --> 00:00:00.300\n{prefix} &amp;&lt;&gt;\nNext\n\n"),
        "38 accents, a space and three displayed punctuation marks fill line one"
    );
}

#[test]
fn a_zero_duration_word_can_share_a_positive_cue() {
    let utterance = segment(vec![word("Two", 100, 100), word("words", 100, 500)]);
    assert_eq!(
        render(&[utterance]).unwrap(),
        "WEBVTT\n\n00:00:00.100 --> 00:00:00.500\nTwo words\n\n"
    );
}
