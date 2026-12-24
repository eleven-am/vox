//! Classifying a replayed turn as exact, wrong, missing, cut off or duplicated, and tallying cohorts.

use crate::live_grpc::audio_clock::ms;
use crate::live_grpc::trials::Trial;
use crate::live_grpc::turn_events::ReceivedFinal;
use crate::transcript_text::words;
use serde_json::json;
use std::time::Duration;
use tokio::time::Instant;
use vox_stt::SAMPLE_RATE;

const ANNOTATION_TOLERANCE: usize = SAMPLE_RATE as usize * 300 / 1_000;

pub(crate) enum TurnResult {
    Exact(f64),
    Wrong,
    Missing,
    Cutoff,
    Duplicate,
}

impl TurnResult {
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::Exact(_) => "exact",
            Self::Wrong => "wrong",
            Self::Missing => "missing",
            Self::Cutoff => "cutoff",
            Self::Duplicate => "duplicate",
        }
    }

    pub(crate) fn latency(&self) -> Option<f64> {
        match self {
            Self::Exact(ms) => Some(*ms),
            _ => None,
        }
    }
}

pub(crate) fn classify(trial: &Trial, last_word: Instant, finals: &[ReceivedFinal]) -> TurnResult {
    if finals.iter().any(|event| {
        event.at < last_word
            || trial
                .resume_sample
                .is_some_and(|resume| event.end_sample <= resume)
    }) {
        return TurnResult::Cutoff;
    }
    match finals {
        [] => TurnResult::Missing,
        [event] if words(&event.text) == words(&trial.expected) => {
            TurnResult::Exact(ms(event.at.duration_since(last_word)))
        }
        [_] => TurnResult::Wrong,
        _ => TurnResult::Duplicate,
    }
}

pub(crate) fn covers_last_word(trial: &Trial, finals: &[ReceivedFinal]) -> bool {
    matches!(
        finals,
        [final_text] if final_text.end_sample + ANNOTATION_TOLERANCE >= trial.last_word
    )
}

#[derive(Default)]
pub(crate) struct Turns {
    pub(crate) exact_ms: Vec<f64>,
    pub(crate) wrong: usize,
    pub(crate) missing: usize,
    pub(crate) cutoff: usize,
    pub(crate) duplicate: usize,
}

pub(crate) fn print_turns(cohort: &str, mut group: Turns) {
    println!(
        "VOX_LIVE_GRPC {}",
        json!({
            "kind":"cohort", "cohort":cohort, "exact":group.exact_ms.len(), "wrong":group.wrong,
            "missing":group.missing, "cutoff":group.cutoff, "p50_ms":percentile(&mut group.exact_ms, 0.50),
            "duplicate":group.duplicate,
            "p90_ms":percentile(&mut group.exact_ms, 0.90),
        })
    );
}

pub(crate) fn percentile(values: &mut [f64], fraction: f64) -> Option<f64> {
    values.sort_by(f64::total_cmp);
    let rank = ((values.len() as f64 * fraction).ceil() as usize).saturating_sub(1);
    values.get(rank).copied()
}

#[test]
fn delayed_fragment_from_before_the_resumption_is_still_a_cutoff() {
    let trial = Trial {
        id: "pause".into(),
        cohort: "original".into(),
        expected: "Keep going".into(),
        last_word: 48000,
        resume_sample: Some(32000),
        pause_ms: 1500,
    };
    let last = Instant::now();
    let correct = ReceivedFinal {
        at: last + Duration::from_millis(900),
        end_sample: 48000,
        text: "Keep going.".into(),
        eou_probability: None,
        preview_id: None,
    };
    assert_eq!(classify(&trial, last, &[correct]).latency(), Some(900.0));
    let fragment = ReceivedFinal {
        at: last - Duration::from_millis(100),
        end_sample: 18000,
        text: "Keep".into(),
        eou_probability: None,
        preview_id: None,
    };
    assert!(matches!(
        classify(&trial, last, std::slice::from_ref(&fragment)),
        TurnResult::Cutoff
    ));
    assert_eq!(
        fragment.replay_measurement(last)["received_from_fixture_end_ms"],
        -100.0
    );
    let delayed_fragment = ReceivedFinal {
        at: last + Duration::from_millis(100),
        ..fragment
    };
    assert!(matches!(
        classify(&trial, last, &[delayed_fragment]),
        TurnResult::Cutoff
    ));
}

#[test]
fn a_single_full_span_final_with_a_wrong_word_is_not_a_cutoff_or_a_pass() {
    let trial = Trial {
        id: "long_pause".into(),
        cohort: "confirmation_continuation".into(),
        expected: "Tomorrow morning would work for me".into(),
        last_word: 80_000,
        resume_sample: Some(64_000),
        pause_ms: 3_000,
    };
    let last_word = Instant::now();
    let recognized = ReceivedFinal {
        at: last_word + Duration::from_secs(2),
        end_sample: trial.last_word,
        text: "Tomorrow morning. What work for me?".into(),
        eou_probability: None,
        preview_id: None,
    };
    assert!(matches!(
        classify(&trial, last_word, &[recognized]),
        TurnResult::Wrong
    ));
}

#[test]
fn two_late_finals_are_not_an_ordinary_word_mismatch() {
    let trial = Trial {
        id: "duplicate".into(),
        cohort: "original".into(),
        expected: "Keep going".into(),
        last_word: 48_000,
        resume_sample: None,
        pause_ms: 0,
    };
    let last_word = Instant::now();
    let wrong = || ReceivedFinal {
        at: last_word + Duration::from_secs(2),
        end_sample: trial.last_word,
        text: "Keeps going".into(),
        eou_probability: None,
        preview_id: None,
    };
    assert!(matches!(
        classify(&trial, last_word, &[wrong(), wrong()]),
        TurnResult::Duplicate
    ));
}
