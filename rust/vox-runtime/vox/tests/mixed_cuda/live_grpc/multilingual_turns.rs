//! Multilingual turn checks and the endpoint holdout report.

use crate::live_grpc::call::Client;
use crate::live_grpc::outcome::{classify, covers_last_word, percentile, TurnResult, Turns};
use crate::live_grpc::trials::{fixture_pcm, load_trials};
use crate::live_grpc::turn_events::observe_turn;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::Path;
use vox::Vox;

pub(crate) async fn check_multilingual(client: &mut Client, root: &Path, vox: &Vox) -> Vec<String> {
    let trials = load_trials(root, "multilingual.jsonl");
    assert_eq!(trials.len(), 6);
    let mut failures = Vec::new();
    for trial in &trials {
        let pcm = fixture_pcm(root, trial);
        let observation = observe_turn(client, vox, &pcm).await;
        let events = &observation.events;
        let outcome = classify(trial, observation.last_word, &events.finals);
        let final_uses_preview = events.final_uses_preview();
        let revoked_draft = !events.previews_revoked_before_final.is_empty();
        let final_covers_speech = covers_last_word(trial, &events.finals);
        let passed = matches!(outcome, TurnResult::Exact(_) | TurnResult::Wrong)
            && final_covers_speech
            && (!trial.cohort.ends_with("_paired") || revoked_draft)
            && (!trial.cohort.ends_with("_complete") || final_uses_preview);
        println!(
            "VOX_LIVE_GRPC {}",
            json!({"kind": "multilingual_turn", "id": trial.id, "cohort": trial.cohort,
                "expected": trial.expected, "pause_ms": trial.pause_ms, "outcome": outcome.name(),
                "fixture_end_to_correct_final_ms": outcome.latency(), "final_uses_preview": final_uses_preview,
                "revoked_draft": revoked_draft, "final_covers_speech": final_covers_speech,
                "passed": passed, "finals": observation.report()})
        );
        if !passed {
            failures.push(trial.id.clone());
        }
    }
    failures
}

pub(crate) async fn report_endpoint_holdout(client: &mut Client, root: &Path, vox: &Vox) {
    let trials = load_trials(root, "endpoint-holdout.jsonl");
    assert_eq!(trials.len(), 54);
    let mut groups = BTreeMap::<&str, Turns>::new();
    let mut holds = BTreeMap::<&str, usize>::new();
    for trial in &trials {
        let (language, _) = trial
            .cohort
            .split_once('_')
            .expect("holdout language and cohort");
        let pcm = fixture_pcm(root, trial);
        let observation = observe_turn(client, vox, &pcm).await;
        let finals = &observation.events.finals;
        let outcome = classify(trial, observation.last_word, finals);
        let outcome = if matches!(outcome, TurnResult::Exact(_) | TurnResult::Wrong)
            && !covers_last_word(trial, finals)
        {
            TurnResult::Cutoff
        } else {
            outcome
        };
        *holds.entry(language).or_default() += usize::from(trial.resume_sample.is_some());
        let group = groups.entry(language).or_default();
        match outcome {
            TurnResult::Exact(ms) => group.exact_ms.push(ms),
            TurnResult::Wrong => group.wrong += 1,
            TurnResult::Missing => group.missing += 1,
            TurnResult::Cutoff => group.cutoff += 1,
            TurnResult::Duplicate => group.duplicate += 1,
        }
        println!(
            "VOX_LIVE_GRPC {}",
            json!({
                "kind": "endpoint_holdout_turn", "id": trial.id, "language": language,
                "pause_ms": trial.pause_ms, "outcome": outcome.name(),
                "last_word_to_correct_final_ms": outcome.latency(),
                "finals": observation.report(),
            })
        );
    }
    for (language, mut group) in groups {
        let exact = group.exact_ms.len();
        let p50 = percentile(&mut group.exact_ms, 0.50);
        let p90 = percentile(&mut group.exact_ms, 0.90);
        println!(
            "VOX_LIVE_GRPC {}",
            json!({
                "kind": "endpoint_holdout_summary", "language": language, "holds": holds[language],
                "exact": exact, "wrong": group.wrong, "missing": group.missing,
                "cutoffs": group.cutoff, "duplicates": group.duplicate,
                "p50_ms": p50, "p90_ms": p90,
            })
        );
    }
}
