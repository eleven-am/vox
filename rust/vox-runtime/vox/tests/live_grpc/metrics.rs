use std::{collections::HashSet, fs, path::Path};

use serde::Deserialize;
use serde_json::json;
use tokio::sync::mpsc::Sender;
use tonic::{transport::Channel, Streaming};

use super::{
    next_reply, send_command, sleep_until, start_reply, timeout, to_pcm, wire, Command,
    ConversationServiceClient, Duration, Instant, ReceiverStream, Reply, Vox, SAMPLE_RATE,
};

const FRAME: usize = 320;
const TAIL: usize = SAMPLE_RATE as usize * 5;
const ASSISTANT_TEXT: &str =
    "The assistant is preparing an unrelated report about railway timetables and coastal weather. ";
type Client = ConversationServiceClient<Channel>;
type Commands = Sender<wire::ConverseClientMessage>;
type Replies = Streaming<wire::ConverseServerMessage>;

pub(super) async fn check_synthesis(client: &mut Client, vox: &Vox) {
    for (name, text) in [
        ("short", "Hello. Can you hear me?".to_owned()),
        ("previously_failed", ASSISTANT_TEXT.repeat(16)),
    ] {
        timeout(Duration::from_secs(30), async {
            let (commands, mut replies) = open(client).await;
            let start = Instant::now();
            start_reply(&commands, name, text).await;
            let (response, pcm) = capture_audio(&mut replies, FRAME).await;
            assert!(!pcm.is_empty());
            println!(
                "VOX_LIVE_GRPC {}",
                json!({
                    "kind": "synthesis_smoke", "case": name, "first_pcm_ms": ms(start.elapsed()),
                    "response_id": response,
                })
            );
            disconnect(commands, replies, vox).await;
        })
        .await
        .unwrap_or_else(|_| panic!("synthesis smoke {name} did not emit PCM"));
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
}

#[derive(Default)]
struct Turns {
    exact_ms: Vec<f64>,
    wrong: usize,
    missing: usize,
    cutoff: usize,
}

pub(super) async fn run(client: &mut Client, root: &Path, vox: &Vox) {
    let manifest =
        fs::read_to_string(root.join("manifest.jsonl")).expect("read pinned live fixtures");
    let trials: Vec<Trial> = manifest
        .lines()
        .map(|line| serde_json::from_str(line).expect("parse fixture"))
        .collect();
    assert!(!trials.is_empty());
    let mut groups = std::collections::BTreeMap::<&str, Turns>::new();
    for trial in &trials {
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
        let (commands, mut replies) = open(client).await;
        let start = Instant::now();
        let last_word = start + audio_time(trial.last_word);
        let send = play(&commands, start, &pcm, TAIL);
        let listen = read_finals(&mut replies, start + audio_time(pcm.len() + TAIL));
        let ((), finals) = tokio::join!(send, listen);
        let outcome = classify(trial, last_word, &finals);
        let group = groups.entry(&trial.cohort).or_default();
        match outcome {
            TurnResult::Exact(ms) => group.exact_ms.push(ms),
            TurnResult::Wrong => group.wrong += 1,
            TurnResult::Missing => group.missing += 1,
            TurnResult::Cutoff => group.cutoff += 1,
        }
        println!(
            "VOX_LIVE_GRPC {}",
            json!({
                "kind": "turn", "id": trial.id, "cohort": trial.cohort, "pause_ms": trial.pause_ms,
                "expected": trial.expected, "outcome": outcome.name(), "correct_final_ms": outcome.latency(),
                "finals": finals.iter().map(|value| &value.text).collect::<Vec<_>>(),
                "final_eou_scores": finals.iter().map(|value| value.eou_probability).collect::<Vec<_>>(),
            })
        );
        disconnect(commands, replies, vox).await;
    }

    let mut exact = Vec::new();
    for (cohort, group) in groups {
        exact.extend_from_slice(&group.exact_ms);
        print_turns(cohort, group);
    }
    let count = exact.len();
    println!(
        "VOX_LIVE_GRPC {}",
        json!({
            "kind": "final_summary", "trials": trials.len(), "exact_uncut": count,
            "p50_ms": percentile(&mut exact, 0.50), "p90_ms": percentile(&mut exact, 0.90),
        })
    );

    let true_trials: Vec<_> = trials
        .iter()
        .filter(|trial| trial.cohort == "original" && trial.pause_ms == 0)
        .take(3)
        .collect();
    let mut real_stops = 0;
    for trial in &true_trials {
        let pcm = to_pcm(&root.join(format!("{}.wav", trial.id)));
        let (commands, mut replies) = open(client).await;
        start_reply(&commands, "overlap", ASSISTANT_TEXT.repeat(16)).await;
        let (response, _) = capture_audio(&mut replies, FRAME).await;
        let observation = observe_overlap(&commands, &mut replies, &response, &pcm).await;
        real_stops += usize::from(observation.cleared_cleanly());
        report_overlap("real", &trial.id, &pcm, Some(&trial.expected), &observation);
        disconnect(commands, replies, vox).await;
    }

    let mut echo_cuts = 0;
    let mut echo_finals = 0;
    let mut echo_resumes = 0;
    for case in 1..=3 {
        let (commands, mut replies) = open(client).await;
        start_reply(&commands, "echo", ASSISTANT_TEXT.repeat(16)).await;
        let (response, pcm) = capture_audio(&mut replies, SAMPLE_RATE as usize * 4).await;
        let observation = observe_overlap(&commands, &mut replies, &response, &pcm).await;
        echo_cuts += usize::from(observation.clear.is_some());
        echo_finals += usize::from(!observation.finals.is_empty());
        echo_resumes += usize::from(observation.resumes > 0 && observation.played_after_resume);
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
    let stop = run_control(client, vox, "stop", &stop, Some("Stop.")).await;
    assert!(
        stop.cleared_cleanly(),
        "short stop did not clear the old reply"
    );
    assert!(matches!(stop.finals.as_slice(), [event] if words(&event.text).as_slice() == ["stop"]));
    let noise = abrupt_noise();
    let noise = run_control(client, vox, "brief_noise", &noise, None).await;
    assert!(
        noise.clear.is_none() && noise.finals.is_empty(),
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
            "echo_trials":3, "echo_hard_cancels":echo_cuts, "echo_with_transcript":echo_finals, "echo_with_resume":echo_resumes,
            "short_stop_cleared":stop.cleared_cleanly(), "brief_noise_suspended":noise.suspend.is_some(),
        })
    );
    assert_eq!(
        real_stops,
        true_trials.len(),
        "real interruptions that did not stop the old reply"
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

async fn control_pcm(text: &str) -> Vec<i16> {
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
    to_pcm(&wave)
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
    let (commands, requests) = tokio::sync::mpsc::channel(2);
    send_command(
        &commands,
        Command::SessionUpdate(wire::ConversationSessionUpdate::default()),
    )
    .await;
    let mut replies = client
        .converse(ReceiverStream::new(requests))
        .await
        .unwrap()
        .into_inner();
    assert!(matches!(
        next_reply(&mut replies).await,
        Reply::SessionCreated(_)
    ));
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

async fn play(commands: &Commands, start: Instant, pcm: &[i16], tail: usize) {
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

async fn read_finals(replies: &mut Replies, deadline: Instant) -> Vec<ReceivedFinal> {
    let mut finals = Vec::new();
    while let Ok(event) = tokio::time::timeout_at(deadline, next_reply(replies)).await {
        if let Reply::TranscriptDone(event) = event {
            finals.push(received_final(event));
        }
    }
    finals
}

fn received_final(event: wire::ConversationTranscriptDone) -> ReceivedFinal {
    ReceivedFinal {
        at: Instant::now(),
        end_sample: event.end_ms as usize * SAMPLE_RATE as usize / 1000,
        text: event.transcript,
        eou_probability: event.eou_probability,
    }
}

enum TurnResult {
    Exact(f64),
    Wrong,
    Missing,
    Cutoff,
}

impl TurnResult {
    fn name(&self) -> &'static str {
        match self {
            Self::Exact(_) => "exact",
            Self::Wrong => "wrong",
            Self::Missing => "missing",
            Self::Cutoff => "cutoff",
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
        _ => TurnResult::Wrong,
    }
}

fn print_turns(cohort: &str, mut group: Turns) {
    println!(
        "VOX_LIVE_GRPC {}",
        json!({
            "kind":"cohort", "cohort":cohort, "exact":group.exact_ms.len(), "wrong":group.wrong,
            "missing":group.missing, "cutoff":group.cutoff, "p50_ms":percentile(&mut group.exact_ms, 0.50),
            "p90_ms":percentile(&mut group.exact_ms, 0.90),
        })
    );
}

fn percentile(values: &mut [f64], fraction: f64) -> Option<f64> {
    values.sort_by(f64::total_cmp);
    let rank = ((values.len() as f64 * fraction).ceil() as usize).saturating_sub(1);
    values.get(rank).copied()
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
    clear: Option<Instant>,
    resumes: usize,
    stale_frames: usize,
    wrong_clear_reason: bool,
    played_after_resume: bool,
    finals: Vec<ReceivedFinal>,
    start: Option<Instant>,
}

impl Overlap {
    fn cleared_cleanly(&self) -> bool {
        self.clear
            .zip(self.suspend)
            .is_some_and(|(clear, suspend)| suspend <= clear)
            && self.stale_frames == 0
            && !self.wrong_clear_reason
    }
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
        let mut candidate_ids = HashSet::new();
        while let Ok(event) = tokio::time::timeout_at(end, next_reply(replies)).await {
            let now = Instant::now();
            match event {
                Reply::AudioSuspend(event) if event.response_id == response => {
                    result.suspend.get_or_insert(now);
                    candidate_ids.insert(event.candidate_id);
                }
                Reply::AudioClear(event) if event.response_id == response => {
                    result.clear.get_or_insert(now);
                    result.wrong_clear_reason |= event.reason != "interrupted";
                }
                Reply::AudioResume(event)
                    if event.response_id == response
                        && candidate_ids.remove(&event.candidate_id) =>
                {
                    result.resumes += 1
                }
                Reply::AudioDelta(event)
                    if event.response_id == response && result.clear.is_some() =>
                {
                    result.stale_frames += 1
                }
                Reply::AudioDelta(event) if event.response_id == response && result.resumes > 0 => {
                    result.played_after_resume = true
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
    println!(
        "VOX_LIVE_GRPC {}",
        json!({
            "kind":"overlap", "case":kind, "id":id, "suspend_ms":observation.suspend.map(since_onset),
            "clear_ms":observation.clear.map(since_onset), "resumes":observation.resumes,
            "audio_after_resume":observation.played_after_resume,
            "stale_audio_frames":observation.stale_frames, "wrong_clear_reason":observation.wrong_clear_reason,
            "correct_final_ms":correct.map(|event| ms(event.at.duration_since(last))),
            "finals":observation.finals.iter().map(|event| &event.text).collect::<Vec<_>>(),
        })
    );
}

fn first_audible_frame(pcm: &[i16]) -> usize {
    FRAME
        * pcm
            .chunks(FRAME)
            .position(|frame| {
                let energy: f64 = frame.iter().map(|sample| f64::from(*sample).powi(2)).sum();
                energy / frame.len() as f64 >= 120.0_f64.powi(2)
            })
            .expect("overlap fixture contains no audible frame")
}

fn audio_time(samples: usize) -> Duration {
    Duration::from_secs_f64(samples as f64 / f64::from(SAMPLE_RATE))
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn words(text: &str) -> Vec<String> {
    text.to_ascii_lowercase()
        .replace('’', "'")
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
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
    };
    assert_eq!(classify(&trial, last, &[correct]).latency(), Some(900.0));
    let fragment = ReceivedFinal {
        at: last + Duration::from_millis(100),
        end_sample: 18000,
        text: "Keep".into(),
        eou_probability: None,
    };
    assert!(matches!(
        classify(&trial, last, &[fragment]),
        TurnResult::Cutoff
    ));
}
