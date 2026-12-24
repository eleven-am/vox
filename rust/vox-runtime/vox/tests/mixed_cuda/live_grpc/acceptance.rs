//! The full live gRPC acceptance run and the failures it reports.

use crate::audio_fixture::to_pcm;
use crate::conversation_stream::start_reply;
use crate::live_grpc::audio_clock::{audio_time, ms, FRAME};
use crate::live_grpc::baseline::ReplayBaseline;
use crate::live_grpc::call::{capture_audio, disconnect, open, Client};
use crate::live_grpc::continuation_checks::{
    check_confirmation_continuations, check_reaction, report_explicit_confirmations,
    report_uninterrupted_control,
};
use crate::live_grpc::control_speech::{abrupt_noise, control_pcm};
use crate::live_grpc::interruption_controls::{
    check_cancel_during_user_pause, check_hold_across_user_pause, check_overlap_before_first_audio,
    run_control,
};
use crate::live_grpc::isolated_evidence::isolated_opening_evidence;
use crate::live_grpc::multilingual_turns::check_multilingual;
use crate::live_grpc::outcome::{classify, percentile, print_turns, TurnResult, Turns};
use crate::live_grpc::overlap::{observe_overlap, report_overlap};
use crate::live_grpc::trials::{fixture_pcm, is_confirmation_trial, load_trials};
use crate::live_grpc::turn_events::observe_turn;
use crate::live_grpc::ASSISTANT_TEXT;
use crate::transcript_text::words;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;
use tokio::time::timeout;
use vox::Vox;
use vox_stt::{SmartTurn, SAMPLE_RATE};

pub(crate) struct AcceptanceFailures {
    pub cutoffs: usize,
    pub missing_finals: usize,
    pub duplicate_finals: usize,
    pub transcript_regressions: Vec<String>,
    pub continuation_failures: Vec<&'static str>,
    pub reaction_failures: Vec<u32>,
    pub multilingual_failures: Vec<String>,
    pub resumed_replies: Vec<String>,
}

pub(crate) async fn run(
    client: &mut Client,
    root: &Path,
    vox: &Vox,
    model: &SmartTurn,
) -> AcceptanceFailures {
    let trials = load_trials(root, "manifest.jsonl");
    assert!(!trials.is_empty());
    let baseline = ReplayBaseline::load(root, &trials);
    let mut transcript_regressions = Vec::new();
    let mut groups = BTreeMap::<&str, Turns>::new();
    let mut explicit_confirmations = Vec::new();
    for trial in &trials {
        let pcm = fixture_pcm(root, trial);
        let observation = observe_turn(client, vox, &pcm).await;
        let outcome = classify(trial, observation.last_word, &observation.events.finals);
        if baseline.regressed(&trial.id, &outcome) {
            transcript_regressions.push(trial.id.clone());
        }
        let group = groups.entry(&trial.cohort).or_default();
        match outcome {
            TurnResult::Exact(ms) => {
                group.exact_ms.push(ms);
                if is_confirmation_trial(trial) {
                    explicit_confirmations.push(ms);
                }
            }
            TurnResult::Wrong => group.wrong += 1,
            TurnResult::Missing => group.missing += 1,
            TurnResult::Cutoff => group.cutoff += 1,
            TurnResult::Duplicate => group.duplicate += 1,
        }
        println!(
            "VOX_LIVE_GRPC {}",
            json!({
                "kind": "turn", "id": trial.id, "cohort": trial.cohort, "pause_ms": trial.pause_ms,
                "endpoint_reference": if trial.cohort == "original" { "rms_trimmed" } else { "annotated_eot" },
                "expected": trial.expected, "outcome": outcome.name(), "endpoint_to_correct_final_ms": outcome.latency(),
                "mid_turn_resume_ms": trial.resume_sample.map(|sample| ms(audio_time(sample))),
                "finals": observation.report(),
            })
        );
    }

    let mut exact = Vec::new();
    let mut cutoffs = 0;
    let mut missing_finals = 0;
    let mut wrong_finals = 0;
    let mut duplicate_finals = 0;
    for (cohort, group) in groups {
        exact.extend_from_slice(&group.exact_ms);
        cutoffs += group.cutoff;
        missing_finals += group.missing;
        wrong_finals += group.wrong;
        duplicate_finals += group.duplicate;
        print_turns(cohort, group);
    }
    let count = exact.len();
    println!(
        "VOX_LIVE_GRPC {}",
        json!({
            "kind": "final_summary", "trials": trials.len(), "exact_uncut": count,
            "cutoffs": cutoffs, "missing_finals": missing_finals, "wrong_finals": wrong_finals,
            "duplicate_finals": duplicate_finals,
            "baseline_commit": baseline.commit, "transcript_regressions": transcript_regressions,
            "turn_previews": true,
            "endpoint_reference": "mixed_rms_trimmed_and_annotated_eot",
            "p50_ms": percentile(&mut exact, 0.50), "p90_ms": percentile(&mut exact, 0.90),
        })
    );

    report_explicit_confirmations(&mut explicit_confirmations);
    let failed_continuations = check_confirmation_continuations(client, vox).await;
    let reaction_failures = check_reaction(client, vox).await;
    let multilingual_failures = check_multilingual(client, root, vox).await;

    let true_trials: Vec<_> = trials
        .iter()
        .filter(|trial| trial.cohort == "original" && trial.pause_ms == 0)
        .take(3)
        .collect();
    let mut real_stops = 0;
    let mut real_finals = 0;
    let mut real_resumed = Vec::new();
    let mut audible_resume = None;
    for trial in &true_trials {
        let pcm = to_pcm(&root.join(format!("{}.wav", trial.id)));
        let (commands, mut replies) = open(client).await;
        start_reply(&commands, "overlap", ASSISTANT_TEXT.repeat(16)).await;
        let (response, _) = capture_audio(&mut replies, FRAME).await;
        let observation = observe_overlap(&commands, &mut replies, &response, &pcm).await;
        real_stops += usize::from(observation.cleared_cleanly());
        real_finals += usize::from(observation.has_correct_final(&trial.expected, pcm.len()));
        if observation.resumes != 0 {
            real_resumed.push(trial.id.clone());
        }
        report_overlap("real", &trial.id, &pcm, Some(&trial.expected), &observation);
        if observation.played_after_resume && audible_resume.is_none() {
            audible_resume = Some((trial.id.as_str(), response, pcm));
        }
        disconnect(commands, replies, vox).await;
    }

    let mut echo_cuts = 0;
    let mut echo_finals = 0;
    let mut echo_resumes = 0;
    let mut echo_audio_during_hold = 0;
    for case in 1..=3 {
        let (commands, mut replies) = open(client).await;
        start_reply(&commands, "echo", ASSISTANT_TEXT.repeat(16)).await;
        let (response, pcm) = capture_audio(&mut replies, SAMPLE_RATE as usize * 4).await;
        let observation = observe_overlap(&commands, &mut replies, &response, &pcm).await;
        echo_cuts += usize::from(observation.clear.is_some());
        echo_finals += usize::from(!observation.finals.is_empty());
        echo_resumes += usize::from(observation.resumes > 0 && observation.played_after_resume);
        echo_audio_during_hold += observation.audio_during_hold;
        report_overlap(
            "kokoro_pcm_loopback",
            &case.to_string(),
            &pcm,
            None,
            &observation,
        );
        disconnect(commands, replies, vox).await;
    }
    let stop = control_pcm("Stop.").await;
    let spoken_stop = run_control(client, vox, "stop", &stop, Some("Stop.")).await;
    assert!(
        spoken_stop.cleared_cleanly(),
        "short stop did not clear the old reply"
    );
    assert_eq!(
        spoken_stop.resumes, 0,
        "short stop resumed the old reply before clearing it"
    );
    assert!(
        matches!(spoken_stop.finals.as_slice(), [event] if words(&event.text).as_slice() == ["stop"])
    );
    check_overlap_before_first_audio(client, vox, &stop).await;
    timeout(
        Duration::from_secs(20),
        check_hold_across_user_pause(client, vox),
    )
    .await
    .expect("hold continuation control timed out");
    check_cancel_during_user_pause(client, vox, &stop).await;
    let noise = abrupt_noise();
    let noise = run_control(client, vox, "brief_noise", &noise, None).await;
    assert!(
        noise.clear.is_none() && noise.finals.is_empty() && noise.audio_during_hold == 0,
        "brief noise cancelled or reached the agent"
    );
    if noise.suspend.is_some() {
        assert!(
            noise.resumes > 0 && noise.played_after_resume,
            "false hold did not resume"
        );
    }
    println!(
        "VOX_LIVE_GRPC {}",
        json!({
            "kind":"interruption_summary", "real_trials":true_trials.len(), "real_cleared_without_stale_audio":real_stops,
            "real_correct_finals":real_finals,
            "real_replies_that_resumed":real_resumed,
            "echo_trials":3, "echo_hard_cancels":echo_cuts, "echo_with_transcript":echo_finals, "echo_with_resume":echo_resumes,
            "echo_audio_during_hold":echo_audio_during_hold,
            "short_stop_cleared":spoken_stop.cleared_cleanly(), "brief_noise_suspended":noise.suspend.is_some(),
        })
    );
    assert_eq!(
        real_stops,
        true_trials.len(),
        "real interruptions that did not stop the old reply"
    );
    assert_eq!(
        real_finals,
        true_trials.len(),
        "incorrect or missing barge-in finals"
    );
    assert_eq!(
        (echo_cuts, echo_finals),
        (0, 0),
        "unwanted cancellations or transcripts during PCM loopback"
    );
    assert_eq!(
        echo_resumes, 3,
        "echo control did not exercise a real hold followed by resumed audio"
    );
    assert_eq!(echo_audio_during_hold, 0, "echo hold leaked audio");
    if let Some((id, response_id, pcm)) = audible_resume {
        let report = match timeout(
            Duration::from_secs(3),
            isolated_opening_evidence(vox, model, &pcm),
        )
        .await
        {
            Ok(Ok(evidence)) => evidence,
            Ok(Err(error)) => json!({"error": error.to_string()}),
            Err(_) => json!({"error": "isolated STT diagnostic exceeded 3 s"}),
        };
        println!(
            "VOX_LIVE_GRPC {}",
            json!({"kind": "isolated_opening_evidence", "id": id, "response_id": response_id, "report": report})
        );
    }
    for failure in &failed_continuations {
        report_uninterrupted_control(client, vox, failure).await;
    }
    AcceptanceFailures {
        cutoffs,
        missing_finals,
        duplicate_finals,
        transcript_regressions,
        continuation_failures: failed_continuations
            .iter()
            .map(|failure| failure.prefix)
            .collect(),
        reaction_failures,
        multilingual_failures,
        resumed_replies: real_resumed,
    }
}
