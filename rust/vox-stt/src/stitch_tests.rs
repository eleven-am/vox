use super::*;
use crate::recording::END_TOLERANCE;

fn window(tokens: &[(&str, u32)], start: u64, end: u64) -> Window {
    Window::from_recognition(
        Recognition {
            text: tokens
                .iter()
                .map(|(text, _)| *text)
                .collect::<String>()
                .trim()
                .into(),
            tokens: tokens.iter().map(|(token, _)| token.to_string()).collect(),
            offsets: tokens.iter().map(|(_, time)| *time).collect(),
            durations: vec![1; tokens.len()],
        },
        start,
        end,
    )
}

#[test]
fn a_single_word_crossing_the_midpoint_is_neither_duplicated_nor_lost() {
    for (first, second) in [(7_200, 8_800), (8_800, 7_200)] {
        let mut stitcher = Stitcher::default();
        assert!(stitcher
            .push(window(
                &[("before", 100), (" hello", 16_000 + first)],
                0,
                32_000
            ))
            .unwrap()
            .is_none());
        let first = stitcher
            .push(window(
                &[("hello", second), (" after", 19_000)],
                16_000,
                40_000,
            ))
            .unwrap()
            .unwrap();
        let second = stitcher.finish().unwrap().unwrap();
        assert_eq!(
            (first.text.as_str(), second.text.as_str()),
            ("before", "hello after")
        );
        assert_eq!(first.end_sample, second.start_sample);
    }
}

#[test]
fn two_deliberate_occurrences_survive_an_overlap() {
    let mut stitcher = Stitcher::recording(true);
    stitcher
        .push(window(
            &[("before", 100), (" go", 20_000), (" go", 28_000)],
            0,
            32_000,
        ))
        .unwrap();
    let first = stitcher
        .push(window(
            &[("go", 4_000), (" go", 12_000), (" after", 20_000)],
            16_000,
            40_000,
        ))
        .unwrap()
        .unwrap();
    let second = stitcher.finish().unwrap().unwrap();
    assert_eq!(
        format!("{} {}", first.text, second.text),
        "before go go after"
    );
    let words: Vec<_> = first
        .words
        .iter()
        .chain(&second.words)
        .map(|word| (word.text.as_str(), word.start_sample))
        .collect();
    assert_eq!(
        words,
        [
            ("before", 100),
            ("go", 20_000),
            ("go", 28_000),
            ("after", 36_000)
        ]
    );
}

#[test]
fn a_retained_word_without_a_duration_withholds_segment_timings() {
    let mut last = window(&[("only", 100), (" offsets", 200)], 0, 400);
    last.recognition.durations.clear();
    let segment = last.into_segment(true).unwrap().unwrap();
    assert_eq!(segment.text, "only offsets");
    assert!(
        segment.words.is_empty(),
        "offset-only input gave {:?}, expected no timings",
        segment.words
    );
}

#[test]
fn discarded_words_without_durations_do_not_suppress_kept_word_times() {
    let mut stitcher = Stitcher::recording(true);
    let mut first = window(&[("again", 300)], 0, 400);
    first.recognition.durations.clear();
    assert!(stitcher.push(first).unwrap().is_none());
    let last = window(&[("again", 100), (" now", 200)], 200, 600);
    assert!(stitcher.push(last).unwrap().is_none());
    let segment = stitcher.finish().unwrap().unwrap();
    assert_eq!(segment.text, "again now");
    assert_eq!(segment.words.len(), 2);
}

#[test]
fn final_window_reports_subword_bounds_without_a_second_decode() {
    let mut stitcher = Stitcher::recording(true);
    let mut recognized = window(&[("Para", 400), ("keet", 1600), (" works", 2400)], 0, 3200);
    recognized.recognition.durations = vec![1000, 1000, 1200];
    stitcher.push(recognized).unwrap();
    let segment = stitcher.finish().unwrap().unwrap();
    assert_eq!(
        segment.words,
        [
            TranscriptWord {
                text: "Parakeet".into(),
                start_sample: 400,
                end_sample: 2400
            },
            TranscriptWord {
                text: "works".into(),
                start_sample: 2400,
                end_sample: 3200
            },
        ]
    );
}

#[test]
fn the_final_word_is_capped_and_the_suffix_removed_regardless_of_duration() {
    const SECOND: u64 = SAMPLE_RATE as u64;
    let speech_end = 17 * SECOND;
    for timed in [true, false] {
        let mut last = window(
            &[
                ("away,", 13 * SAMPLE_RATE),
                (" I", 14 * SAMPLE_RATE),
                (" was", 14 * SAMPLE_RATE + 1),
            ],
            3 * SECOND,
            18 * SECOND,
        );
        last.recognition.durations = vec![2 * SAMPLE_RATE, 1, 1];
        let mut stitcher = Stitcher::recording(timed);
        stitcher.push(last).expect("add final window");
        let segment = stitcher
            .finish_recording(Some(speech_end), END_TOLERANCE)
            .expect("finish")
            .expect("kept word");
        assert_eq!(segment.text, "away,", "kept words with timed={timed}");
        assert_eq!(
            segment.end_sample,
            18 * SECOND,
            "recording end with timed={timed}"
        );
        assert_eq!(
            segment.words.len(),
            usize::from(timed),
            "timings with timed={timed}"
        );
        if timed {
            assert_eq!(segment.words[0].end_sample, speech_end, "last speech end");
        }
    }
}

fn final_word_end(start_ms: u32, end_ms: u32, speech_end_ms: u32) -> u64 {
    let samples = |ms| ms * SAMPLE_RATE / 1000;
    let mut last = window(
        &[("away,", samples(start_ms))],
        0,
        u64::from(15 * SAMPLE_RATE),
    );
    last.recognition.durations = vec![samples(end_ms - start_ms)];
    let mut stitcher = Stitcher::recording(true);
    stitcher.push(last).expect("push final word");
    let kept = stitcher
        .finish_recording(Some(u64::from(samples(speech_end_ms))), END_TOLERANCE)
        .expect("finish")
        .expect("retain final word");
    kept.words[0].end_sample
}

#[test]
fn a_plausible_word_end_survives_silero_timing_jitter() {
    for end in [14_160, 14_176] {
        assert_eq!(
            final_word_end(13_840, end, 14_064),
            u64::from(end * SAMPLE_RATE / 1000),
            "away at 13840–{end} ms and detected end 14064 ms"
        );
    }
}

#[test]
fn a_word_stretched_into_silence_is_capped_at_the_speech_end() {
    for end in [12_161, 14_720] {
        assert_eq!(
            final_word_end(11_760, end, 12_048),
            u64::from(12_048 * SAMPLE_RATE / 1000),
            "away at 11760–{end} ms and detected end 12048 ms"
        );
    }
}
