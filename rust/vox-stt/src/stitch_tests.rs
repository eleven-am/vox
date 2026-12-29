use super::*;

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

fn captured_tail(
    timestamps: bool,
    start_seconds: u64,
    away: u32,
    extra: u32,
    duration: u32,
) -> Stitcher {
    let start = start_seconds * u64::from(SAMPLE_RATE);
    let mut last = window(
        &[("away,", away), (" I", extra), (" was", 238_080)],
        start,
        start + 240_000,
    );
    last.recognition.durations = vec![extra - away, duration, 0];
    let mut stitcher = Stitcher::recording(timestamps);
    stitcher.push(last).unwrap();
    stitcher
}

#[test]
fn a_quiet_tail_excludes_terminal_guesses_even_when_the_first_has_duration() {
    for (offset, away, extra, duration) in [
        (3, 221_440, 238_080, 0),
        (5, 188_160, 235_520, 1_280),
        (7, 156_160, 235_520, 1_280),
    ] {
        let signal_end = 17 * 16_000;
        for noise in [0.0, 0.001, 0.00316] {
            let mut audio = vec![noise; 240_000];
            audio[..(signal_end - offset * 16_000) as usize].fill(0.15);
            assert_trimmed_tail(offset, away, extra, duration, &audio);
        }
    }
}

fn assert_trimmed_tail(offset: u64, away: u32, extra: u32, duration: u32, audio: &[f32]) {
    let signal_end = 17 * 16_000;
    for timed in [true, false] {
        let segment = captured_tail(timed, offset, away, extra, duration)
            .finish_file(audio)
            .unwrap()
            .unwrap();
        assert_eq!(
            segment.text,
            "away,",
            "offset={offset}, timed={timed}, noise={}",
            audio.last().unwrap()
        );
        assert_eq!(segment.end_sample, (offset + 15) * 16_000);
        if timed {
            assert_eq!(segment.words.len(), 1);
            assert_eq!(segment.words[0].end_sample, signal_end);
        } else {
            assert!(segment.words.is_empty());
        }
    }
}

#[test]
fn uniformly_quiet_audio_has_no_detectable_drop() {
    let segment = captured_tail(false, 5, 188_160, 235_520, 1_280)
        .finish_file(&vec![0.00001; 240_000])
        .unwrap()
        .unwrap();
    assert_eq!(segment.text, "away, I was");
}

#[test]
fn a_quiet_last_word_survives_after_louder_speech() {
    let mut audio = vec![0.001; 240_000];
    audio[..160_000].fill(0.15);
    let quiet_rms = 10_f32.powf(-45.0 / 20.0);
    audio[235_520..238_400].fill(quiet_rms);
    let segment = captured_tail(false, 5, 188_160, 235_520, 1_280)
        .finish_file(&audio)
        .unwrap()
        .unwrap();
    assert_eq!(segment.text, "away, I was");
}
