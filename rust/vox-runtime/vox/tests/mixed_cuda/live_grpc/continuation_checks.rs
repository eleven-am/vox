//! Turns that pause and then continue must not be finalised early.

use crate::live_grpc::call::Client;
use crate::live_grpc::control_speech::control_pcm;
use crate::live_grpc::outcome::{classify, percentile, TurnResult};
use crate::live_grpc::trials::Trial;
use crate::live_grpc::turn_events::observe_turn;
use serde_json::json;
use std::time::Duration;
use tokio::time::timeout;
use vox::Vox;
use vox_stt::SAMPLE_RATE;

const RETIRED_CONFIRMATION_P90_MS: f64 = 1741.9;
const RETIRED_REACTION_MS: f64 = 3441.0;

pub(crate) struct FailedContinuation {
    pub(crate) prefix: &'static str,
    pub(crate) expected: String,
    pub(crate) uninterrupted_pcm: Vec<i16>,
}

pub(crate) fn report_explicit_confirmations(exact_ms: &mut [f64]) {
    let p90_ms = percentile(exact_ms, 0.90);
    println!(
        "VOX_LIVE_GRPC {}",
        json!({"kind": "explicit_confirmations", "exact": exact_ms.len(), "p90_ms": p90_ms,
            "previous_word_based_p90_ms": RETIRED_CONFIRMATION_P90_MS})
    );
}

pub(crate) async fn check_confirmation_continuations(
    client: &mut Client,
    vox: &Vox,
) -> Vec<FailedContinuation> {
    let mut failures = Vec::new();
    for (prefix, continuation, pause_ms) in [
        ("Yes.", "But actually make it Tuesday.", 1_600),
        ("Yes, correct.", "But actually make it Tuesday.", 1_400),
        ("Tomorrow morning.", "Would work for me.", 3_000),
        (
            "I have already sent the revised schedule to everyone.",
            "But I can still make another change.",
            1_100,
        ),
        (
            "I have already sent the revised schedule to everyone, but",
            "I can still make another change.",
            1_800,
        ),
    ] {
        let prefix_pcm = control_pcm(prefix).await;
        let continuation_pcm = control_pcm(continuation).await;
        let resume_sample = prefix_pcm.len() + SAMPLE_RATE as usize * pause_ms / 1000;
        let mut pcm = prefix_pcm.clone();
        pcm.resize(resume_sample, 0);
        pcm.extend_from_slice(&continuation_pcm);
        let trial = Trial {
            id: prefix.into(),
            cohort: "confirmation_continuation".into(),
            expected: format!("{prefix} {continuation}"),
            last_word: pcm.len(),
            resume_sample: Some(resume_sample),
            pause_ms: pause_ms as u32,
        };
        let observation = observe_turn(client, vox, &pcm).await;
        let outcome = classify(&trial, observation.last_word, &observation.events.finals);
        println!(
            "VOX_LIVE_GRPC {}",
            json!({"kind": "confirmation_continuation", "prefix": prefix, "pause_ms": pause_ms,
                "expected": trial.expected, "outcome": outcome.name(), "finals": observation.report()})
        );
        if !matches!(outcome, TurnResult::Exact(_)) {
            failures.push(FailedContinuation {
                prefix,
                expected: trial.expected,
                uninterrupted_pcm: [prefix_pcm, continuation_pcm].concat(),
            });
        }
    }
    failures
}

pub(crate) async fn check_reaction(client: &mut Client, vox: &Vox) -> Vec<u32> {
    let reaction_text = "Oh jeez.";
    let reaction = control_pcm(reaction_text).await;
    let continuation = control_pcm("I forgot to send the schedule.").await;
    let mut failures = Vec::new();
    for (pause_ms, expected) in [
        (0, reaction_text),
        (2_000, "Oh jeez. I forgot to send the schedule."),
        (3_000, "Oh jeez. I forgot to send the schedule."),
    ] {
        let mut pcm = reaction.clone();
        let resume_sample = (pause_ms != 0)
            .then(|| reaction.len() + SAMPLE_RATE as usize * pause_ms as usize / 1_000);
        if let Some(resume_sample) = resume_sample {
            pcm.resize(resume_sample, 0);
            pcm.extend_from_slice(&continuation);
        }
        let trial = Trial {
            id: "short_reaction".into(),
            cohort: "short_reaction".into(),
            expected: expected.into(),
            last_word: pcm.len(),
            resume_sample,
            pause_ms,
        };
        let observation = observe_turn(client, vox, &pcm).await;
        let events = &observation.events;
        let outcome = classify(&trial, observation.last_word, &events.finals);
        let revoked_draft = events.preview_was_revoked(reaction_text);
        let final_uses_preview = events.final_uses_preview();
        let passed = match outcome {
            TurnResult::Exact(_) if pause_ms == 0 => final_uses_preview && !revoked_draft,
            TurnResult::Exact(_) => revoked_draft,
            _ => false,
        };
        println!(
            "VOX_LIVE_GRPC {}",
            json!({"kind": "short_reaction", "pause_ms": pause_ms, "outcome": outcome.name(),
                "fixture_end_to_correct_final_ms": outcome.latency(), "final_uses_preview": final_uses_preview,
                "previous_word_based_standalone_ms": (pause_ms == 0).then_some(RETIRED_REACTION_MS),
                "revoked_draft": revoked_draft, "passed": passed, "finals": observation.report()})
        );
        if !passed {
            failures.push(pause_ms);
        }
    }
    failures
}

pub(crate) async fn report_uninterrupted_control(
    client: &mut Client,
    vox: &Vox,
    failure: &FailedContinuation,
) {
    let result = timeout(
        Duration::from_secs(12),
        observe_turn(client, vox, &failure.uninterrupted_pcm),
    )
    .await;
    let report = match result {
        Ok(observation) => json!({"finals": observation.report()}),
        Err(_) => json!({"error": "uninterrupted control exceeded 12 seconds"}),
    };
    println!(
        "VOX_LIVE_GRPC {}",
        json!({"kind": "uninterrupted_confirmation_control", "prefix": failure.prefix,
            "expected": failure.expected, "report": report})
    );
}
