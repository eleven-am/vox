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
            durations: Vec::new(),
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
