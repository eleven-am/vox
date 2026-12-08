use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

use serde::Deserialize;
use serde_json::json;
use tokio::sync::mpsc::Sender;
use tonic::{transport::Channel, Streaming};
use vox_stt::{
    EndpointModels, EvidenceRequest, EvidenceSource, LiveEvent, LiveFormat, LiveSession, SmartTurn,
};

use super::{
    next_reply, send_command, sleep_until, start_reply, timeout, to_pcm, wire, Command,
    ConversationServiceClient, Duration, Instant, ReceiverStream, Reply, Vox, SAMPLE_RATE,
};

const FRAME: usize = 320;
const TAIL: usize = SAMPLE_RATE as usize * 5;
const ANNOTATION_TOLERANCE: usize = SAMPLE_RATE as usize * 300 / 1_000;
const RETIRED_CONFIRMATION_P90_MS: f64 = 1741.9;
const RETIRED_REACTION_MS: f64 = 3441.0;
const ASSISTANT_TEXT: &str =
    "The assistant is preparing an unrelated report about railway timetables and coastal weather. ";
const STREAMED_CLAUSE: &str = "Before I send the report to everyone who worked on the project, ";
const CONTINUATION_TEST_PAUSE_MS: usize = 480;
const SPEAKER_PREFILL: Duration = Duration::from_millis(60);
const SPEAKER_SAMPLE_RATE: u32 = 48_000;
type Client = ConversationServiceClient<Channel>;
type Commands = Sender<wire::ConverseClientMessage>;
type Replies = Streaming<wire::ConverseServerMessage>;

pub(super) async fn check_synthesis(client: &mut Client, vox: &Vox) {
    for (name, text, minimum_seconds) in [
        ("short", "Hello. Can you hear me?".to_owned(), 1),
        (
            "previously_failed_sentence",
            ASSISTANT_TEXT.trim().to_owned(),
            2,
        ),
        ("sustained_reply", ASSISTANT_TEXT.repeat(3), 8),
    ] {
        println!(
            "VOX_LIVE_GRPC {}",
            json!({"kind": "synthesis_smoke_started", "case": name})
        );
        timeout(Duration::from_secs(30), async {
            let (commands, mut replies) = open_conversation(
                client,
                wire::ConversationSessionUpdate {
                    sample_rate: SPEAKER_SAMPLE_RATE,
                    ..Default::default()
                },
            )
            .await;
            let start = Instant::now();
            start_reply(&commands, name, text).await;
            let playout = observe_playout(&mut replies, name).await;
            let first_packet = playout.first_packet.expect("reply did not emit audio");
            println!(
                "VOX_LIVE_GRPC {}",
                json!({
                    "kind": "synthesis_smoke", "case": name, "response_id": playout.response,
                    "first_pcm_ms": ms(first_packet.duration_since(start)),
                    "playout_audio_ms": ms(playout.duration()),
                    "playout_underflow_ms": ms(playout.worst_underflow),
                })
            );
            assert!(playout.has_speech, "{name} did not emit audible speech");
            assert!(
                playout.duration() >= Duration::from_secs(minimum_seconds),
                "{name} emitted less audio than expected"
            );
            assert_eq!(
                playout.worst_underflow,
                Duration::ZERO,
                "{name} starved the 60 ms speaker buffer"
            );
            disconnect(commands, replies, vox).await;
        })
        .await
        .unwrap_or_else(|_| panic!("synthesis smoke {name} timed out"));
    }
    timeout(Duration::from_secs(30), check_streamed_clause(client, vox))
        .await
        .expect("streamed clause did not synthesize and complete");
}

#[derive(Default)]
struct Playout {
    response: String,
    first_packet: Option<Instant>,
    started: Option<Instant>,
    samples: usize,
    has_speech: bool,
    worst_underflow: Duration,
}

impl Playout {
    fn duration(&self) -> Duration {
        Duration::from_secs_f64(self.samples as f64 / f64::from(SPEAKER_SAMPLE_RATE))
    }

    fn observe(&mut self, received: Instant, samples: usize) {
        self.first_packet.get_or_insert(received);
        if let Some(started) = self.started {
            let queued_until = started + self.duration();
            self.worst_underflow = self
                .worst_underflow
                .max(received.saturating_duration_since(queued_until));
        }
        self.samples += samples;
        if self.started.is_none() && self.duration() >= SPEAKER_PREFILL {
            self.started = Some(received);
        }
    }
}

async fn observe_playout(replies: &mut Replies, generation: &str) -> Playout {
    let mut playout = Playout::default();
    let mut sequence = 0;
    loop {
        match next_reply(replies).await {
            Reply::ResponseCreated(event) => {
                assert_eq!(event.generation_id, generation);
                playout.response = event.response_id;
            }
            Reply::AudioDelta(event) => {
                let now = Instant::now();
                assert_eq!(event.response_id, playout.response);
                sequence += 1;
                assert_eq!(event.sequence, sequence);
                assert_eq!(event.sample_rate, SPEAKER_SAMPLE_RATE);
                assert!(!event.audio.is_empty() && event.audio.len() % 2 == 0);
                playout.observe(now, event.audio.len() / 2);
                playout.has_speech |= event
                    .audio
                    .chunks_exact(2)
                    .any(|sample| i16::from_le_bytes([sample[0], sample[1]]).unsigned_abs() >= 32);
            }
            Reply::ResponseDone(event) => {
                assert_eq!(event.generation_id, generation);
                assert_eq!(event.response_id, playout.response);
                return playout;
            }
            Reply::AudioSuspend(_) | Reply::AudioClear(_) | Reply::ResponseCancelled(_) => {
                panic!("a no-input reply was interrupted")
            }
            Reply::Error(event) => panic!("synthesis failed: {}", event.code),
            _ => (),
        }
    }
}

#[test]
fn playout_detects_late_packets_after_prefill_but_not_startup_delay() {
    let mut playout = Playout::default();
    let opening = Instant::now() + Duration::from_secs(2);
    let frame = SPEAKER_SAMPLE_RATE as usize / 50;
    for offset in [0, 25, 48, 85] {
        playout.observe(opening + Duration::from_millis(offset), frame);
    }
    assert_eq!(playout.worst_underflow, Duration::ZERO);
    playout.observe(opening + Duration::from_millis(140), frame);
    assert_eq!(playout.worst_underflow, Duration::from_millis(12));
}

async fn check_streamed_clause(client: &mut Client, vox: &Vox) {
    let (commands, mut replies) = open(client).await;
    let generation = "streamed_clause";
    send_command(
        &commands,
        Command::ResponseStart(wire::ConversationResponseStart {
            generation_id: generation.into(),
            ..Default::default()
        }),
    )
    .await;
    let start = Instant::now();
    send_command(
        &commands,
        Command::ResponseDelta(wire::ConversationResponseDelta {
            generation_id: generation.into(),
            delta: STREAMED_CLAUSE.into(),
            ..Default::default()
        }),
    )
    .await;
    let (response, _) = capture_audio(&mut replies, FRAME).await;
    let first_pcm_ms = ms(start.elapsed());
    send_command(
        &commands,
        Command::ResponseDelta(wire::ConversationResponseDelta {
            generation_id: generation.into(),
            delta: "I will check the numbers once more.".into(),
            ..Default::default()
        }),
    )
    .await;
    send_command(
        &commands,
        Command::ResponseCommit(wire::ConversationResponseCommit {
            generation_id: generation.into(),
        }),
    )
    .await;
    wait_for_synthesis_done(&mut replies, generation, &response).await;
    println!(
        "VOX_LIVE_GRPC {}",
        json!({"kind": "synthesis_smoke", "case": generation, "first_pcm_ms": first_pcm_ms,
            "first_pcm_before_commit": true, "response_id": response})
    );
    disconnect(commands, replies, vox).await;
}

async fn wait_for_synthesis_done(replies: &mut Replies, generation: &str, response: &str) {
    loop {
        match next_reply(replies).await {
            Reply::ResponseDone(event) => {
                assert_eq!(event.generation_id, generation);
                assert_eq!(event.response_id, response);
                return;
            }
            Reply::ResponseCancelled(event) => panic!("synthesis cancelled: {}", event.reason),
            _ => (),
        }
    }
}

#[derive(Deserialize)]
struct Trial {
    id: String,
    cohort: String,
    expected: String,
    last_word: usize,
    resume_sample: Option<usize>,
    #[serde(default)]
    pause_ms: u32,
}

struct ReceivedFinal {
    at: Instant,
    end_sample: usize,
    text: String,
    eou_probability: Option<f32>,
    preview_id: Option<u64>,
}

struct TurnObservation {
    last_word: Instant,
    events: TurnEvents,
}

impl TurnObservation {
    fn report(&self) -> Vec<serde_json::Value> {
        self.events
            .finals
            .iter()
            .map(|value| value.replay_measurement(self.last_word))
            .collect()
    }
}

#[derive(Default)]
struct TurnEvents {
    finals: Vec<ReceivedFinal>,
    previews: BTreeMap<u64, String>,
    previews_revoked_before_final: BTreeSet<u64>,
}

impl TurnEvents {
    fn preview_was_revoked(&self, transcript: &str) -> bool {
        let expected = words(transcript);
        self.previews_revoked_before_final
            .iter()
            .filter_map(|id| self.previews.get(id))
            .any(|text| words(text) == expected)
    }

    fn final_uses_preview(&self) -> bool {
        let [final_text] = self.finals.as_slice() else {
            return false;
        };
        final_text.preview_id.is_some_and(|id| {
            !self.previews_revoked_before_final.contains(&id)
                && self.previews.get(&id) == Some(&final_text.text)
        })
    }
}

struct FailedContinuation {
    prefix: &'static str,
    expected: String,
    uninterrupted_pcm: Vec<i16>,
}

#[derive(Deserialize)]
struct ReplayBaseline {
    commit: String,
    exact: usize,
    mismatches: Vec<String>,
}

impl ReplayBaseline {
    fn load(root: &Path, trials: &[Trial]) -> Self {
        let contents = fs::read_to_string(root.join("live-grpc-baseline.json"))
            .expect("read verified live gRPC baseline");
        let baseline: Self = serde_json::from_str(&contents).expect("parse live gRPC baseline");
        let ids: BTreeSet<_> = trials.iter().map(|trial| trial.id.as_str()).collect();
        let mismatches: BTreeSet<_> = baseline.mismatches.iter().map(String::as_str).collect();
        assert_eq!(ids.len(), trials.len(), "duplicate fixture ID");
        assert_eq!(mismatches.len(), baseline.mismatches.len());
        assert!(mismatches.is_subset(&ids), "baseline fixture set changed");
        assert_eq!(ids.len() - mismatches.len(), baseline.exact);
        baseline
    }

    fn regressed(&self, id: &str, outcome: &TurnResult) -> bool {
        !matches!(outcome, TurnResult::Exact(_)) && !self.mismatches.iter().any(|known| known == id)
    }
}

#[derive(Default)]
struct Turns {
    exact_ms: Vec<f64>,
    wrong: usize,
    missing: usize,
    cutoff: usize,
    duplicate: usize,
}

pub(super) struct AcceptanceFailures {
    pub cutoffs: usize,
    pub missing_finals: usize,
    pub duplicate_finals: usize,
    pub transcript_regressions: Vec<String>,
    pub continuation_failures: Vec<&'static str>,
    pub reaction_failures: Vec<u32>,
    pub multilingual_failures: Vec<String>,
    pub resumed_replies: Vec<String>,
}

pub(super) async fn run(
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

fn is_confirmation_trial(trial: &Trial) -> bool {
    if trial.cohort != "short_reply" {
        return false;
    }
    match words(&trial.expected).as_slice() {
        [word] => word == "correct",
        [first, second] => first == "yes" && second == "correct",
        _ => false,
    }
}

fn report_explicit_confirmations(exact_ms: &mut [f64]) {
    let p90_ms = percentile(exact_ms, 0.90);
    println!(
        "VOX_LIVE_GRPC {}",
        json!({"kind": "explicit_confirmations", "exact": exact_ms.len(), "p90_ms": p90_ms,
            "previous_word_based_p90_ms": RETIRED_CONFIRMATION_P90_MS})
    );
}

async fn check_confirmation_continuations(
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

async fn check_reaction(client: &mut Client, vox: &Vox) -> Vec<u32> {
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

fn load_trials(root: &Path, manifest: &str) -> Vec<Trial> {
    fs::read_to_string(root.join(manifest))
        .expect("read pinned live fixtures")
        .lines()
        .map(|line| serde_json::from_str(line).expect("parse fixture"))
        .collect()
}

fn fixture_pcm(root: &Path, trial: &Trial) -> Vec<i16> {
    let pcm = to_pcm(&root.join(format!("{}.wav", trial.id)));
    assert_eq!(
        trial.last_word,
        pcm.len(),
        "fixture sample clock: {}",
        trial.id
    );
    assert!(
        pcm.iter().any(|sample| sample.unsigned_abs() >= 32),
        "fixture contains no usable speech: {}",
        trial.id
    );
    pcm
}

async fn check_multilingual(client: &mut Client, root: &Path, vox: &Vox) -> Vec<String> {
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

pub(super) async fn endpoint_holdout(
    client: &mut Client,
    root: &Path,
    vox: &Vox,
    candidate: bool,
) -> bool {
    let trials = load_trials(root, "endpoint-holdout.jsonl");
    assert_eq!(trials.len(), 54);
    let guard_path = root.join("endpoint-guard-results.json");
    let guard: BTreeMap<String, String> = if candidate {
        serde_json::from_slice(&fs::read(&guard_path).expect("guard arm results")).unwrap()
    } else {
        BTreeMap::new()
    };
    assert!(!candidate || guard.len() == trials.len());
    let mut outcomes = BTreeMap::new();
    let mut groups = BTreeMap::<&str, Turns>::new();
    let mut holds = BTreeMap::<&str, usize>::new();
    let mut regressions = Vec::new();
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
        let guard_exact = candidate && guard[&trial.id] == "exact";
        if guard_exact && !matches!(outcome, TurnResult::Exact(_)) {
            regressions.push(trial.id.as_str());
        }
        outcomes.insert(trial.id.as_str(), outcome.name());
        *holds.entry(language).or_default() += usize::from(trial.resume_sample.is_some());
        let group = groups.entry(language).or_default();
        match outcome {
            TurnResult::Exact(ms) if !candidate || guard_exact => group.exact_ms.push(ms),
            TurnResult::Exact(_) => (),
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
    if !regressions.is_empty() {
        println!(
            "VOX_LIVE_GRPC {}",
            json!({"kind": "endpoint_holdout_regressions", "ids": regressions})
        );
    }
    if !candidate {
        fs::write(guard_path, serde_json::to_vec(&outcomes).unwrap())
            .expect("store guard arm results");
    }
    let mut passed = regressions.is_empty();
    for (language, mut group) in groups {
        let exact = group.exact_ms.len();
        let p50 = percentile(&mut group.exact_ms, 0.50);
        let p90 = percentile(&mut group.exact_ms, 0.90);
        let latency_passed =
            exact >= 8 && p50.is_some_and(|ms| ms <= 1200.0) && p90.is_some_and(|ms| ms <= 2000.0);
        let safety_passed = group.cutoff == 0 && group.missing == 0 && group.duplicate == 0;
        passed &= latency_passed && safety_passed;
        println!(
            "VOX_LIVE_GRPC {}",
            json!({
                "kind": "endpoint_holdout_summary", "language": language, "holds": holds[language],
                "matched_exact_for_latency": exact, "wrong": group.wrong, "missing": group.missing,
                "cutoffs": group.cutoff, "duplicates": group.duplicate,
                "p50_ms": p50, "p90_ms": p90, "latency_passed": latency_passed,
                "safety_passed": safety_passed,
            })
        );
    }
    passed
}

fn covers_last_word(trial: &Trial, finals: &[ReceivedFinal]) -> bool {
    matches!(
        finals,
        [final_text] if final_text.end_sample + ANNOTATION_TOLERANCE >= trial.last_word
    )
}

async fn report_uninterrupted_control(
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

async fn observe_turn(client: &mut Client, vox: &Vox, pcm: &[i16]) -> TurnObservation {
    let (commands, mut replies) = open_with_previews(client).await;
    let start = Instant::now();
    let ((), events) = tokio::join!(
        play(&commands, start, pcm, TAIL),
        read_turn_events(&mut replies, start + audio_time(pcm.len() + TAIL)),
    );
    disconnect(commands, replies, vox).await;
    TurnObservation {
        last_word: start + audio_time(pcm.len()),
        events,
    }
}

async fn isolated_opening_evidence(
    vox: &Vox,
    model: &SmartTurn,
    pcm: &[i16],
) -> vox_stt::Result<serde_json::Value> {
    let LiveSession {
        mut input,
        mut output,
    } = vox.stt.open_conversation(
        LiveFormat {
            sample_rate: SAMPLE_RATE,
            channels: 1,
        },
        EndpointModels::Acoustic(model.clone()),
        false,
    )?;
    let control = input.evidence_control();
    let start = Instant::now();
    let opening = &pcm[..pcm.len().min(2 * SAMPLE_RATE as usize)];
    let send = async {
        let mut sent = 0;
        for frame in opening.chunks(FRAME) {
            sent += frame.len();
            sleep_until(start + audio_time(sent)).await;
            input.send_pcm16(frame).await?;
        }
        Ok::<(), vox_stt::Error>(())
    };
    let inspect = async {
        let mut request = None;
        let mut onset_ms = None;
        let mut evidence = Vec::new();
        while let Ok(event) =
            tokio::time::timeout_at(start + Duration::from_millis(2800), output.next_event()).await
        {
            let Some(event) = event? else {
                break;
            };
            match event {
                LiveEvent::SpeechStarted { sample } if request.is_none() => {
                    let active = EvidenceRequest {
                        speech_start: sample,
                        candidate_id: 1,
                    };
                    request = Some(active);
                    onset_ms = Some(ms(start.elapsed()));
                    control.request(request);
                }
                LiveEvent::InterruptionEvidence {
                    request: active,
                    source: source @ (EvidenceSource::OpeningWindow | EvidenceSource::RetryWindow),
                    text,
                } if Some(active) == request => {
                    evidence.push(json!({"source": format!("{source:?}"), "received_ms": ms(start.elapsed()), "text": text}));
                }
                _ => (),
            }
        }
        Ok(
            json!({"speech_started_received_ms": onset_ms, "input_ms": ms(audio_time(opening.len())), "evidence": evidence}),
        )
    };
    let ((), evidence) = tokio::try_join!(send, inspect)?;
    Ok(evidence)
}

async fn check_overlap_before_first_audio(client: &mut Client, vox: &Vox, stop: &[i16]) {
    let (commands, mut replies) = open(client).await;
    let generation = "unspoken_reply";
    send_command(
        &commands,
        Command::ResponseStart(wire::ConversationResponseStart {
            generation_id: generation.into(),
            ..Default::default()
        }),
    )
    .await;
    let response = loop {
        if let Reply::ResponseCreated(event) = next_reply(&mut replies).await {
            assert_eq!(event.generation_id, generation);
            break event.response_id;
        }
    };
    send_command(
        &commands,
        Command::ResponseDelta(wire::ConversationResponseDelta {
            generation_id: generation.into(),
            delta: "This is the next stop".into(),
            ..Default::default()
        }),
    )
    .await;
    let outcome = observe_overlap(&commands, &mut replies, &response, stop).await;
    report_overlap("before_first_audio", "stop", stop, Some("Stop."), &outcome);
    assert!(outcome.cleared_cleanly(), "unspoken reply was not cleared");
    assert!(outcome.has_correct_final("Stop.", stop.len()));
    assert_eq!(outcome.reply_frames, 0, "unspoken reply emitted audio");
    disconnect(commands, replies, vox).await;
}

async fn check_cancel_during_user_pause(client: &mut Client, vox: &Vox, speech: &[i16]) {
    let (commands, mut replies) = open(client).await;
    send_command(
        &commands,
        Command::ResponseStart(wire::ConversationResponseStart {
            generation_id: "old_reply".into(),
            allow_interruptions: Some(false),
            ..Default::default()
        }),
    )
    .await;
    assert!(
        matches!(next_reply(&mut replies).await, Reply::ResponseCreated(event) if event.generation_id == "old_reply")
    );
    let wait_for_pause = async {
        loop {
            match next_reply(&mut replies).await {
                Reply::SpeechStopped(_) => return,
                Reply::TranscriptDone(_) => panic!("the user turn already committed"),
                _ => (),
            }
        }
    };
    tokio::select! {
        biased;
        _ = wait_for_pause => (),
        _ = play(&commands, Instant::now(), speech, TAIL) => panic!("no user speech pause"),
    }
    send_command(
        &commands,
        Command::ResponseCancel(wire::ConversationResponseCancel {
            generation_id: "old_reply".into(),
        }),
    )
    .await;
    send_command(
        &commands,
        Command::ResponseStart(wire::ConversationResponseStart {
            generation_id: "too_soon".into(),
            ..Default::default()
        }),
    )
    .await;
    let rejection = timeout(Duration::from_secs(3), async {
        let mut old_cancelled = false;
        loop {
            match replies.message().await.unwrap().unwrap().msg.unwrap() {
                Reply::ResponseCancelled(event) => {
                    assert_eq!(event.generation_id, "old_reply");
                    assert_eq!(event.reason, "client_cancelled");
                    old_cancelled = true;
                }
                Reply::Error(error) => {
                    assert!(old_cancelled, "old reply was not canceled");
                    return error;
                }
                Reply::ResponseCreated(_) => {
                    panic!("cancel reopened reply admission before the user's final")
                }
                Reply::TranscriptDone(_) => panic!("pause committed without enough silence"),
                _ => (),
            }
        }
    })
    .await
    .expect("premature reply did not resolve");
    assert_eq!(rejection.generation_id, "too_soon");
    assert_eq!(rejection.code, "response_rejected_user_speech");
    assert!(rejection.recoverable);
    let start = Instant::now();
    let ((), events) = tokio::join!(
        play(&commands, start, &[], TAIL),
        read_turn_events(&mut replies, start + audio_time(TAIL)),
    );
    assert!(
        matches!(events.finals.as_slice(), [event] if words(&event.text).as_slice() == ["stop"])
    );
    start_reply(&commands, "after_final", "I heard you.".into()).await;
    timeout(Duration::from_secs(5), async {
        let (response, _) = capture_audio(&mut replies, FRAME).await;
        wait_for_synthesis_done(&mut replies, "after_final", &response).await;
    })
    .await
    .expect("reply after final did not finish");
    disconnect(commands, replies, vox).await;
}

async fn check_hold_across_user_pause(client: &mut Client, vox: &Vox) {
    let mut pcm = control_pcm("Take.").await;
    pcm.resize(
        pcm.len() + SAMPLE_RATE as usize * CONTINUATION_TEST_PAUSE_MS / 1000,
        0,
    );
    pcm.extend(control_pcm("The first left.").await);
    let (commands, mut replies) = open_with_policy(
        client,
        Some(wire::ConversationTurnPolicy {
            partial_interrupts: Some(false),
            ..Default::default()
        }),
    )
    .await;
    start_reply(&commands, "continued_hold", ASSISTANT_TEXT.repeat(16)).await;
    let (response, _) = capture_audio(&mut replies, FRAME).await;
    let observation = observe_overlap(&commands, &mut replies, &response, &pcm).await;
    report_overlap(
        "hold_across_user_pause",
        "continued_hold",
        &pcm,
        Some("Take the first left."),
        &observation,
    );
    assert_eq!(
        observation.speech_starts, 2,
        "fixture did not resume speech"
    );
    assert_eq!(
        observation.suspends, 1,
        "continuing speech opened another hold"
    );
    assert_eq!(observation.resumes_at_second_onset, Some(0));
    assert_eq!(
        observation.resumes, 1,
        "the original hold must still time out"
    );
    assert!(
        observation
            .longest_resumed_hold
            .is_some_and(|hold| { hold < Duration::from_millis(1500) }),
        "continuing speech restarted the hold deadline"
    );
    assert!(observation.cleared_cleanly());
    assert!(observation.has_correct_final("Take the first left.", pcm.len()));
    disconnect(commands, replies, vox).await;
}

async fn run_control(
    client: &mut Client,
    vox: &Vox,
    name: &str,
    pcm: &[i16],
    expected: Option<&str>,
) -> Overlap {
    let (commands, mut replies) = open(client).await;
    start_reply(&commands, name, ASSISTANT_TEXT.repeat(16)).await;
    let (response, _) = capture_audio(&mut replies, FRAME).await;
    let outcome = observe_overlap(&commands, &mut replies, &response, pcm).await;
    report_overlap(name, name, pcm, expected, &outcome);
    disconnect(commands, replies, vox).await;
    outcome
}

pub(super) async fn control_pcm(text: &str) -> Vec<i16> {
    let directory = tempfile::tempdir().unwrap();
    let wave = directory.path().join("control.wav");
    let status = tokio::process::Command::new("espeak-ng")
        .args(["-v", "en-us", "-w"])
        .arg(&wave)
        .arg(text)
        .status()
        .await
        .unwrap();
    assert!(status.success());
    let mut pcm = to_pcm(&wave);
    let end = last_audible_frame_end(&pcm).expect("control phrase contained no audible speech");
    pcm.truncate(end);
    pcm
}

fn abrupt_noise() -> Vec<i16> {
    let mut random = 17_u32;
    (0..SAMPLE_RATE / 20)
        .map(|_| {
            random = random.wrapping_mul(1664525).wrapping_add(1013904223);
            (random >> 16) as i16 / 3
        })
        .collect()
}

async fn open(client: &mut Client) -> (Commands, Replies) {
    open_with_policy(client, None).await
}

pub(super) async fn open_with_previews(client: &mut Client) -> (Commands, Replies) {
    open_conversation(
        client,
        wire::ConversationSessionUpdate {
            turn_previews: true,
            ..Default::default()
        },
    )
    .await
}

async fn open_with_policy(
    client: &mut Client,
    policy: Option<wire::ConversationTurnPolicy>,
) -> (Commands, Replies) {
    open_conversation(
        client,
        wire::ConversationSessionUpdate {
            policy,
            ..Default::default()
        },
    )
    .await
}

async fn open_conversation(
    client: &mut Client,
    update: wire::ConversationSessionUpdate,
) -> (Commands, Replies) {
    let (commands, requests) = tokio::sync::mpsc::channel(2);
    let turn_previews = update.turn_previews;
    send_command(&commands, Command::SessionUpdate(update)).await;
    let mut replies = client
        .converse(ReceiverStream::new(requests))
        .await
        .unwrap()
        .into_inner();
    let Reply::SessionCreated(session) = next_reply(&mut replies).await else {
        panic!("missing session creation");
    };
    assert_eq!(session.turn_previews, turn_previews);
    (commands, replies)
}

async fn disconnect(commands: Commands, replies: Replies, vox: &Vox) {
    drop(replies);
    drop(commands);
    timeout(Duration::from_secs(5), async {
        while vox.stt.load().live_sessions != 0 || vox.tts.load().replies != 0 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("gRPC call retained model admission");
}

pub(super) async fn play(commands: &Commands, start: Instant, pcm: &[i16], tail: usize) {
    let silence = vec![0; tail];
    let mut sent = 0;
    for frame in pcm.chunks(FRAME).chain(silence.chunks(FRAME)) {
        sent += frame.len();
        sleep_until(start + audio_time(sent)).await;
        send_command(
            commands,
            Command::AudioAppend(wire::ConversationAudioAppend {
                pcm16: frame
                    .iter()
                    .flat_map(|sample| sample.to_le_bytes())
                    .collect(),
                sample_rate: SAMPLE_RATE,
            }),
        )
        .await;
    }
}

async fn read_turn_events(replies: &mut Replies, deadline: Instant) -> TurnEvents {
    let mut events = TurnEvents::default();
    while let Ok(event) = tokio::time::timeout_at(deadline, next_reply(replies)).await {
        match event {
            Reply::TranscriptDone(event) => events.finals.push(received_final(event)),
            Reply::TurnPreview(event) if events.finals.is_empty() => {
                events.previews.insert(event.preview_id, event.transcript);
            }
            Reply::TurnPreviewRevoked(event) if events.finals.is_empty() => {
                if events.previews.contains_key(&event.preview_id) {
                    events
                        .previews_revoked_before_final
                        .insert(event.preview_id);
                }
            }
            _ => (),
        }
    }
    events
}

fn received_final(event: wire::ConversationTranscriptDone) -> ReceivedFinal {
    assert!(
        event.language.is_empty(),
        "recognizer did not supply a language"
    );
    ReceivedFinal {
        at: Instant::now(),
        end_sample: event.end_ms as usize * SAMPLE_RATE as usize / 1000,
        text: event.transcript,
        eou_probability: event.eou_probability,
        preview_id: event.preview_id,
    }
}

impl ReceivedFinal {
    fn replay_measurement(&self, fixture_end: Instant) -> serde_json::Value {
        let received_from_fixture_end_ms = if self.at >= fixture_end {
            ms(self.at.duration_since(fixture_end))
        } else {
            -ms(fixture_end.duration_since(self.at))
        };
        json!({
            "text": self.text,
            "speech_end_ms": ms(audio_time(self.end_sample)),
            "received_from_fixture_end_ms": received_from_fixture_end_ms,
            "eou_probability": self.eou_probability,
        })
    }
}

enum TurnResult {
    Exact(f64),
    Wrong,
    Missing,
    Cutoff,
    Duplicate,
}

impl TurnResult {
    fn name(&self) -> &'static str {
        match self {
            Self::Exact(_) => "exact",
            Self::Wrong => "wrong",
            Self::Missing => "missing",
            Self::Cutoff => "cutoff",
            Self::Duplicate => "duplicate",
        }
    }

    fn latency(&self) -> Option<f64> {
        match self {
            Self::Exact(ms) => Some(*ms),
            _ => None,
        }
    }
}

fn classify(trial: &Trial, last_word: Instant, finals: &[ReceivedFinal]) -> TurnResult {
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

fn print_turns(cohort: &str, mut group: Turns) {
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

fn percentile(values: &mut [f64], fraction: f64) -> Option<f64> {
    values.sort_by(f64::total_cmp);
    let rank = ((values.len() as f64 * fraction).ceil() as usize).saturating_sub(1);
    values.get(rank).copied()
}

#[test]
fn an_improved_fixture_cannot_hide_a_new_transcript_regression() {
    let baseline = ReplayBaseline {
        commit: String::new(),
        exact: 1,
        mismatches: vec!["known_mismatch".into()],
    };
    assert!(!baseline.regressed("known_mismatch", &TurnResult::Exact(700.0)));
    assert!(baseline.regressed("previously_exact", &TurnResult::Wrong));
    assert!(!baseline.regressed("known_mismatch", &TurnResult::Wrong));
}

async fn capture_audio(replies: &mut Replies, at_least: usize) -> (String, Vec<i16>) {
    let mut pcm = Vec::new();
    let mut response = None;
    loop {
        if let Reply::AudioDelta(event) = next_reply(replies).await {
            assert_eq!(event.sample_rate, SAMPLE_RATE);
            assert_eq!(
                response.get_or_insert(event.response_id.clone()).as_str(),
                event.response_id
            );
            pcm.extend(
                event
                    .audio
                    .chunks_exact(2)
                    .map(|p| i16::from_le_bytes([p[0], p[1]])),
            );
            if pcm.len() >= at_least && pcm.iter().any(|sample| sample.unsigned_abs() >= 32) {
                return (response.unwrap(), pcm);
            }
        }
    }
}

#[derive(Default)]
struct Overlap {
    suspend: Option<Instant>,
    suspends: usize,
    clear: Option<Instant>,
    confirmation: Option<(Instant, String)>,
    resumes: usize,
    speech_starts: usize,
    resumes_at_second_onset: Option<usize>,
    longest_resumed_hold: Option<Duration>,
    speech_boundaries: Vec<SpeechBoundary>,
    resume_times: Vec<Instant>,
    stale_frames: usize,
    audio_during_hold: usize,
    reply_frames: usize,
    wrong_clear_reason: bool,
    played_after_resume: bool,
    finals: Vec<ReceivedFinal>,
    start: Option<Instant>,
}

struct SpeechBoundary {
    kind: &'static str,
    timestamp_ms: u32,
    received_at: Instant,
}

impl Overlap {
    fn cleared_cleanly(&self) -> bool {
        self.clear
            .zip(self.suspend)
            .is_some_and(|(clear, suspend)| suspend <= clear)
            && self.stale_frames == 0
            && self.audio_during_hold == 0
            && !self.wrong_clear_reason
    }

    fn has_correct_final(&self, expected: &str, input_samples: usize) -> bool {
        let Some((start, clear)) = self.start.zip(self.clear) else {
            return false;
        };
        matches!(self.finals.as_slice(), [event]
            if event.at >= clear
                && event.at >= start + audio_time(input_samples)
                && words(&event.text) == words(expected))
    }
}

#[test]
fn barge_in_requires_the_only_correct_final_after_input_and_clear() {
    let start = Instant::now();
    let input_samples = SAMPLE_RATE as usize;
    let input_end = start + audio_time(input_samples);
    let clear = input_end + Duration::from_millis(100);
    let mut observation = Overlap {
        start: Some(start),
        clear: Some(start),
        finals: vec![ReceivedFinal {
            at: input_end - Duration::from_millis(1),
            end_sample: input_samples,
            text: "Wait, please.".into(),
            eou_probability: None,
            preview_id: None,
        }],
        ..Default::default()
    };
    assert!(!observation.has_correct_final("Wait, please.", input_samples));
    observation.clear = Some(clear);
    observation.finals[0].at = input_end;
    assert!(!observation.has_correct_final("Wait, please.", input_samples));
    observation.finals[0].at = clear;
    assert!(observation.has_correct_final("Wait, please.", input_samples));
}

async fn observe_overlap(
    commands: &Commands,
    replies: &mut Replies,
    response: &str,
    pcm: &[i16],
) -> Overlap {
    let start = Instant::now();
    let end = start + audio_time(pcm.len() + TAIL);
    let listen = async {
        let mut result = Overlap {
            start: Some(start),
            ..Default::default()
        };
        let mut held_by = None;
        while let Ok(event) = tokio::time::timeout_at(end, next_reply(replies)).await {
            let now = Instant::now();
            match event {
                Reply::SpeechStarted(event) => {
                    result.speech_starts += 1;
                    if result.speech_starts == 2 {
                        result.resumes_at_second_onset = Some(result.resumes);
                    }
                    result.speech_boundaries.push(SpeechBoundary {
                        kind: "started",
                        timestamp_ms: event.timestamp_ms,
                        received_at: now,
                    });
                }
                Reply::SpeechStopped(event) => result.speech_boundaries.push(SpeechBoundary {
                    kind: "stopped",
                    timestamp_ms: event.timestamp_ms,
                    received_at: now,
                }),
                Reply::InterruptionDetected(event) if event.response_id == response => {
                    result.confirmation = Some((now, event.partial_transcript));
                }
                Reply::AudioSuspend(event) if event.response_id == response => {
                    result.suspend.get_or_insert(now);
                    result.suspends += 1;
                    held_by = Some((event.candidate_id, now));
                }
                Reply::AudioClear(event) if event.response_id == response => {
                    result.clear.get_or_insert(now);
                    result.wrong_clear_reason |= event.reason != "interrupted";
                    held_by = None;
                }
                Reply::AudioResume(event) if event.response_id == response => {
                    if let Some((_, since)) = held_by.take_if(|(id, _)| *id == event.candidate_id) {
                        let elapsed = now.duration_since(since);
                        result.longest_resumed_hold =
                            result.longest_resumed_hold.max(Some(elapsed));
                        result.resumes += 1;
                        result.resume_times.push(now);
                    }
                }
                Reply::AudioDelta(event) if event.response_id == response => {
                    result.reply_frames += 1;
                    if result.clear.is_some() {
                        result.stale_frames += 1;
                    } else if held_by.is_some() {
                        result.audio_during_hold += 1;
                    } else if result.resumes > 0 {
                        result.played_after_resume = true;
                    }
                }
                Reply::TranscriptDone(event) => result.finals.push(received_final(event)),
                _ => (),
            }
        }
        result
    };
    tokio::join!(play(commands, start, pcm, TAIL), listen).1
}

fn report_overlap(
    kind: &str,
    id: &str,
    pcm: &[i16],
    expected: Option<&str>,
    observation: &Overlap,
) {
    let start = observation.start.unwrap();
    let first = first_audible_frame(pcm);
    let last = start + audio_time(pcm.len());
    let correct = observation.finals.iter().find(|event| {
        expected.is_some_and(|reference| words(&event.text) == words(reference)) && event.at >= last
    });
    let since_onset =
        |instant: Instant| ms(instant.saturating_duration_since(start + audio_time(first)));
    let confirmation = observation.confirmation.as_ref().map(
        |(at, text)| json!({"onset_to_confirmation_ms": since_onset(*at), "transcript": text}),
    );
    let speech_boundaries: Vec<_> = observation
        .speech_boundaries
        .iter()
        .map(|boundary| {
            json!({"kind": boundary.kind, "stream_ms": boundary.timestamp_ms,
                "received_ms": ms(boundary.received_at.duration_since(start))})
        })
        .collect();
    let resume_times: Vec<_> = observation
        .resume_times
        .iter()
        .map(|at| ms(at.duration_since(start)))
        .collect();
    println!(
        "VOX_LIVE_GRPC {}",
        json!({
            "kind":"overlap", "case":kind, "id":id, "suspend_ms":observation.suspend.map(since_onset),
            "clear_ms":observation.clear.map(since_onset), "resumes":observation.resumes,
            "speech_starts":observation.speech_starts, "suspends":observation.suspends,
            "resumes_at_second_onset":observation.resumes_at_second_onset,
            "speech_boundaries":speech_boundaries, "resume_received_ms":resume_times,
            "confirmation":confirmation,
            "audio_after_resume":observation.played_after_resume,
            "longest_resumed_hold_ms":observation.longest_resumed_hold.map(ms),
            "audio_during_hold":observation.audio_during_hold,
            "reply_frames":observation.reply_frames,
            "stale_audio_frames":observation.stale_frames, "wrong_clear_reason":observation.wrong_clear_reason,
                "input_end_to_first_exact_event_ms":correct.map(|event| ms(event.at.duration_since(last))),
            "finals":observation.finals.iter().map(|event| &event.text).collect::<Vec<_>>(),
        })
    );
}

fn first_audible_frame(pcm: &[i16]) -> usize {
    FRAME
        * pcm
            .chunks(FRAME)
            .position(|frame| frame_rms(frame) >= 120.0)
            .expect("overlap fixture contains no audible frame")
}

fn last_audible_frame_end(pcm: &[i16]) -> Option<usize> {
    let frames = pcm.chunks(FRAME);
    let peak = frames.clone().map(frame_rms).fold(0.0_f64, f64::max);
    if peak == 0.0 {
        return None;
    }
    let threshold = (f64::from(i16::MAX) * 0.01).min(peak * 0.25);
    let last = frames.map(frame_rms).rposition(|rms| rms >= threshold)?;
    Some(((last + 1) * FRAME).min(pcm.len()))
}

fn frame_rms(frame: &[i16]) -> f64 {
    let energy: f64 = frame.iter().map(|sample| f64::from(*sample).powi(2)).sum();
    (energy / frame.len() as f64).sqrt()
}

#[test]
fn control_endpoint_excludes_trailing_silence_and_keeps_a_partial_speech_frame() {
    let mut pcm = vec![0; FRAME];
    pcm.extend([2000; FRAME]);
    pcm.extend([0; FRAME * 2]);
    assert_eq!(last_audible_frame_end(&pcm), Some(FRAME * 2));
    pcm.truncate(FRAME + 10);
    assert_eq!(last_audible_frame_end(&pcm), Some(FRAME + 10));
    assert_eq!(last_audible_frame_end(&[0; FRAME]), None);
}

fn audio_time(samples: usize) -> Duration {
    Duration::from_secs_f64(samples as f64 / f64::from(SAMPLE_RATE))
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .replace('’', "'")
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .map(|word| word.trim_matches('\''))
        .filter(|word| !word.is_empty())
        .map(str::to_owned)
        .collect()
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

#[test]
fn replay_preserves_accents_when_checking_transcript_words() {
    assert_eq!(words("L'ÉTÉ, ¿sí?"), ["l'été", "sí"]);
    assert_ne!(words("sí"), words("si"));
}
