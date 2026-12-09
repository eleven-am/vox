use std::{
    collections::{BTreeMap, HashMap, HashSet},
    env,
    error::Error,
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::time::{sleep_until, timeout, Instant};
use vox_stt::{
    turn_replay::{self, Observation, PauseEvidence, PauseOutcome},
    Config, Limits, LiveEvent, LiveFormat, LiveSession, SmartTurn, Stt, SAMPLE_RATE,
};

const FRAME: usize = 320;
const TAIL: usize = SAMPLE_RATE as usize * 5;
const MAX_SPEECH: usize = SAMPLE_RATE as usize * 13;
const EARLY_SCORE_THRESHOLDS: [f32; 5] = [0.85, 0.90, 0.95, 0.98, 0.99];
const MULTILINGUAL_CONTROLS: [&str; 6] = [
    "es_complete",
    "es_natural_hold",
    "es_paired",
    "fr_complete",
    "fr_natural_hold",
    "fr_paired",
];
type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Clone, Copy)]
enum Arm {
    Baseline,
    SmartTurn,
}

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::SmartTurn => "smart-turn",
        }
    }

    fn endpoint_policy(self) -> &'static str {
        match self {
            Self::Baseline => "silence",
            Self::SmartTurn => "adaptive-resumption-risk",
        }
    }
}

#[derive(Deserialize)]
struct Trial {
    id: String,
    #[serde(default)]
    cohort: String,
    last_word: usize,
    #[serde(default)]
    expected: String,
    #[serde(default)]
    pause_ms: u32,
    resume_sample: Option<u64>,
    #[serde(default)]
    resume_samples: Vec<u64>,
    group: Option<String>,
    language: Option<String>,
}

struct Cases {
    trials: Vec<Trial>,
    digest: String,
}

#[derive(Serialize)]
struct CaseResult<'a> {
    id: &'a str,
    cohort: &'a str,
    pause_ms: u32,
    cutoff: bool,
    exact: bool,
    duplicate: bool,
    final_ms: Option<f64>,
    predictions: usize,
    paired_requests: usize,
    overlaps: usize,
    overlap_ms: f64,
    last_word_sample: usize,
    pauses: Vec<PauseEvidence>,
    last_onset: Option<u64>,
    last_segment: Option<(u64, u64)>,
}

fn valid_case_set(trials: &[Trial]) -> bool {
    let original = trials
        .iter()
        .filter(|trial| trial.cohort == "original")
        .count();
    let short = trials
        .iter()
        .filter(|trial| trial.cohort == "short_reply")
        .count();
    let mut holds = BTreeMap::new();
    for trial in trials.iter().filter(|trial| trial.cohort == "natural_hold") {
        if !(1000..=3000).contains(&trial.pause_ms) || trial.resume_sample.is_none() {
            return false;
        }
        let bucket = (trial.pause_ms / 500 * 500).min(2500);
        *holds.entry(bucket).or_insert(0) += 1;
    }
    let fixtures: FixturePlan = serde_json::from_str(include_str!("../fixtures.json"))
        .expect("pinned replay fixture plan must be valid");
    let targets: BTreeMap<_, _> = fixtures
        .natural_holds
        .into_iter()
        .map(|bucket| (bucket.min_pause_ms, bucket.count))
        .collect();
    original == 34
        && short == 12
        && trials.len() == original + short + holds.values().sum::<usize>()
        && holds == targets
}

#[derive(Deserialize)]
struct FixturePlan {
    natural_holds: Vec<HoldBucket>,
}

#[derive(Deserialize)]
struct HoldBucket {
    min_pause_ms: u32,
    count: usize,
}

struct Final {
    delivered_at: Instant,
    end_sample: u64,
    text: String,
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).map(PathBuf::from).collect();
    match args.as_slice() {
        [command, model, input] if command == Path::new("score") => {
            let detector = SmartTurn::load(model)?;
            let audio = read_pcm(input)?;
            let audio: Vec<_> = audio.into_iter().map(|sample| f32::from(sample) / 32768.0).collect();
            println!("{}", detector.score(&audio)?);
            Ok(())
        }
        [command, model, input] if command == Path::new("score-features") => {
            println!("{}", score_reference_features(model, input)?);
            Ok(())
        }
        [command, fixtures, manifest, silero, model] if command == Path::new("collect") => {
            collect(fixtures, manifest, silero, SmartTurn::load(model)?)
        }
        [command, baseline, smart] if command == Path::new("compare") => compare(baseline, smart),
        [command, smart] if command == Path::new("sweep") => sweep(smart),
        [arm, fixtures, checkpoint, warmup, silero, worker, model] => {
            let arm = match arm.to_str() {
                Some("baseline") => Arm::Baseline,
                Some("smart-turn") => Arm::SmartTurn,
                _ => return Err("expected baseline or smart-turn".into()),
            };
            let cases = load_cases(fixtures)?;
            let detector = match arm {
                Arm::Baseline => None,
                Arm::SmartTurn => Some(SmartTurn::load(model)?),
            };
            let stt = Stt::start(Config {
                cuda_worker: worker.to_path_buf(),
                cuda_device: 0,
                parakeet_directory: checkpoint.to_path_buf(),
                silero_model: silero.to_path_buf(),
                cuda_warmup_wav: warmup.to_path_buf(),
                limits: Limits {
                    live_sessions: 1,
                    ..Limits::default()
                },
            })?;
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()?;
            let result = runtime.block_on(run(arm, fixtures, cases, &stt, detector));
            stt.shutdown();
            result
        }
        _ => Err(concat!(
            "usage: vox-turn-replay <baseline|smart-turn> <fixtures> <checkpoint> ",
            "<warmup.wav> <silero.onnx> <worker> <smart-turn.onnx>; ",
            "or score <smart-turn.onnx> <16k.wav>; or score-features <smart-turn.onnx> <features.f32le>; ",
            "or compare <baseline.log> <smart-turn.log>; or sweep <smart-turn.log>; ",
            "or collect <fixtures> <manifest.jsonl> <silero.onnx> <smart-turn.onnx>"
        )
        .into()),
    }
}

fn collect(root: &Path, manifest: &Path, silero: &Path, detector: SmartTurn) -> Result<()> {
    let manifest = fs::read_to_string(manifest)?;
    let trials = parse_trials(&manifest)?;
    if trials.is_empty() {
        return Err("calibration manifest has no trials".into());
    }
    let mut ids = HashSet::new();
    let mut digest = Sha256::new();
    digest.update(manifest.as_bytes());
    for trial in &trials {
        validate_id(trial, &mut ids)?;
        let group = trial
            .group
            .as_deref()
            .filter(|s| !s.is_empty())
            .ok_or("missing source group")?;
        let language = trial
            .language
            .as_deref()
            .filter(|s| !s.is_empty())
            .ok_or("missing language")?;
        let wav = root.join(format!("{}.wav", trial.id));
        digest.update(fs::read(&wav)?);
        let mut pcm = read_pcm(&wav)?;
        validate_audio(trial, &pcm)?;
        let pcm_bytes: Vec<_> = pcm.iter().flat_map(|sample| sample.to_le_bytes()).collect();
        let pcm_sha256 = format!("{:x}", Sha256::digest(pcm_bytes));
        pcm.resize(pcm.len() + TAIL, 0);
        let observation = vox_stt::collect_turn_audio(silero, detector.clone(), &pcm)?;
        println!(
            "case={}",
            serde_json::json!({
                "id": trial.id, "group": group, "language": language, "cohort": trial.cohort,
                "last_word_sample": trial.last_word, "resume_sample": trial.resume_sample,
                "resume_samples": trial.resume_samples,
                "pcm_sha256": pcm_sha256,
                "pauses": observation.pauses, "last_onset": observation.last_onset,
                "last_segment": observation.last_segment,
            })
        );
    }
    println!(
        "summary={}",
        serde_json::json!({
            "arm": "collect", "count": trials.len(), "fingerprint": format!("{:x}", digest.finalize())
        })
    );
    Ok(())
}

fn score_reference_features(model: &Path, path: &Path) -> Result<f32> {
    let bytes = fs::read(path)?;
    if bytes.len() != SmartTurn::feature_count() * size_of::<f32>() {
        return Err("Smart Turn feature tensor has the wrong length".into());
    }
    let values: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect();
    Ok(SmartTurn::load(model)?.score_reference_features(&values)?)
}

fn load_cases(root: &Path) -> Result<Cases> {
    let manifest = fs::read_to_string(root.join("manifest.jsonl"))?;
    let mut trials = parse_trials(&manifest)?;
    if !valid_case_set(&trials) {
        return Err("incomplete benchmark fixtures".into());
    }
    let mut digest = Sha256::new();
    digest.update(manifest.as_bytes());
    match fs::read_to_string(root.join("multilingual.jsonl")) {
        Ok(controls) => {
            let extra = parse_trials(&controls)?;
            let mut cohorts: Vec<_> = extra.iter().map(|trial| trial.cohort.as_str()).collect();
            cohorts.sort_unstable();
            if cohorts != MULTILINGUAL_CONTROLS {
                return Err("incomplete multilingual development controls".into());
            }
            digest.update(controls.as_bytes());
            trials.extend(extra);
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
        Err(error) => return Err(error.into()),
    }
    let mut ids = HashSet::new();
    for trial in &trials {
        validate_id(trial, &mut ids)?;
        digest.update(fs::read(root.join(format!("{}.wav", trial.id)))?);
    }
    Ok(Cases {
        trials,
        digest: format!("{:x}", digest.finalize()),
    })
}

fn validate_id<'a>(trial: &'a Trial, ids: &mut HashSet<&'a str>) -> Result<()> {
    if trial.id.is_empty()
        || !trial
            .id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
        || !ids.insert(&trial.id)
    {
        return Err("invalid or duplicate trial id".into());
    }
    Ok(())
}

fn validate_audio(trial: &Trial, pcm: &[i16]) -> Result<()> {
    let mid_turn = |sample| sample > 0 && sample < pcm.len() as u64;
    if pcm.len() != trial.last_word
        || !trial
            .resume_sample
            .into_iter()
            .chain(trial.resume_samples.iter().copied())
            .all(mid_turn)
        || !trial
            .resume_samples
            .windows(2)
            .all(|pair| pair[0] < pair[1])
    {
        return Err("fixture timestamps did not match audio".into());
    }
    Ok(())
}

fn parse_trials(manifest: &str) -> Result<Vec<Trial>> {
    Ok(manifest
        .lines()
        .map(serde_json::from_str)
        .collect::<std::result::Result<_, _>>()?)
}

fn read_pcm(path: &Path) -> Result<Vec<i16>> {
    let mut wav = hound::WavReader::open(path)?;
    let spec = wav.spec();
    if spec.channels != 1
        || spec.sample_rate != SAMPLE_RATE
        || spec.bits_per_sample != 16
        || wav.duration() as usize > MAX_SPEECH
    {
        return Err(format!("invalid 16 kHz replay WAV: {}", path.display()).into());
    }
    Ok(wav
        .samples::<i16>()
        .collect::<std::result::Result<_, _>>()?)
}

async fn run(
    arm: Arm,
    root: &Path,
    cases: Cases,
    stt: &Stt,
    detector: Option<SmartTurn>,
) -> Result<()> {
    let warmup = replay(root, stt, detector.clone(), &cases.trials[0]).await?;
    let warmed = if detector.is_some() {
        warmup.predictions > 0 && warmup.paired_requests > 0
    } else {
        warmup.final_ms.is_some()
    };
    if !warmed {
        return Err("warm-up did not exercise the requested path".into());
    }
    let cpu_start = cpu_usec()?;
    let started = Instant::now();
    let mut observation = Observation::default();
    for trial in &cases.trials {
        let result = replay(root, stt, detector.clone(), trial).await?;
        observation.predictions += result.predictions;
        observation.paired_requests += result.paired_requests;
        observation.overlaps += result.overlaps;
        observation.overlap_ms += result.overlap_ms;
        println!("case={}", serde_json::to_string(&result)?);
    }
    if detector.is_some() && observation.overlaps == 0 {
        return Err("Smart Turn and Parakeet did not overlap".into());
    }
    println!(
        "summary={}",
        serde_json::json!({
            "arm": arm.name(), "endpoint_policy": arm.endpoint_policy(),
            "fingerprint": cases.digest, "count": cases.trials.len(),
            "cpu_seconds": (cpu_usec()? - cpu_start) as f64 / 1e6,
            "wall_seconds": started.elapsed().as_secs_f64(),
            "peak_ram_bytes": cgroup_value("memory.peak")?, "predictions": observation.predictions,
            "paired_requests": observation.paired_requests, "overlaps": observation.overlaps,
            "overlap_ms": observation.overlap_ms,
        })
    );
    Ok(())
}

async fn replay<'a>(
    root: &Path,
    stt: &Stt,
    detector: Option<SmartTurn>,
    trial: &'a Trial,
) -> Result<CaseResult<'a>> {
    let mut pcm = read_pcm(&root.join(format!("{}.wav", trial.id)))?;
    validate_audio(trial, &pcm)?;
    pcm.resize(pcm.len() + TAIL, 0);
    let format = LiveFormat {
        sample_rate: SAMPLE_RATE,
        channels: 1,
    };
    let (live, trace) = if let Some(detector) = detector {
        let (live, trace) = turn_replay::open(stt, format, detector)?;
        (live, Some(trace))
    } else {
        (stt.open_live(format)?, None)
    };
    let LiveSession {
        mut input,
        mut output,
    } = live;
    let started = Instant::now();
    let last_word = started + samples_duration(trial.last_word);
    let (tail_done, mut paced) = tokio::sync::oneshot::channel();
    let (stop, keep_open) = tokio::sync::oneshot::channel();
    let send = async {
        let mut delivered = 0;
        for packet in pcm.chunks(FRAME) {
            delivered += packet.len();
            sleep_until(started + samples_duration(delivered)).await;
            input.send_pcm16(packet).await?;
        }
        tail_done
            .send(())
            .map_err(|_| "receiver stopped before the end of replay")?;
        keep_open.await?;
        input.finish().await?;
        Ok::<_, Box<dyn Error>>(())
    };
    let receive = async {
        let mut finals = Vec::new();
        let mut text = String::new();
        let mut stop = Some(stop);
        loop {
            tokio::select! {
                biased;
                event = output.next_event() => match event? {
                    Some(LiveEvent::Transcript(segment)) if stop.is_some() => {
                        if !text.is_empty() { text.push(' '); }
                        text.push_str(&segment.text);
                    }
                    Some(LiveEvent::UtteranceCompleted { end_sample }) if stop.is_some() => {
                        finals.push(Final { delivered_at: Instant::now(), end_sample, text: std::mem::take(&mut text) });
                    }
                    Some(_) => {},
                    None => break,
                },
                done = &mut paced, if stop.is_some() => {
                    done?;
                    stop.take().unwrap().send(()).map_err(|_| "replay input closed")?;
                },
            }
        }
        Ok::<_, Box<dyn Error>>(finals)
    };
    let (_, finals) = timeout(Duration::from_secs(30), async {
        tokio::try_join!(send, receive)
    })
    .await??;
    let observation = trace
        .map(turn_replay::Trace::finish)
        .transpose()?
        .unwrap_or_default();
    Ok(score(trial, last_word, finals, observation))
}

fn samples_duration(samples: usize) -> Duration {
    Duration::from_secs_f64(samples as f64 / f64::from(SAMPLE_RATE))
}

fn score(
    trial: &Trial,
    last_word: Instant,
    finals: Vec<Final>,
    observation: Observation,
) -> CaseResult<'_> {
    let cutoff = finals.iter().any(|item| {
        item.delivered_at < last_word
            || trial
                .resume_sample
                .into_iter()
                .chain(trial.resume_samples.iter().copied())
                .any(|resume| item.end_sample <= resume)
    });
    let first = finals.iter().find(|item| item.delivered_at >= last_word);
    let duplicate = finals.len() > 1;
    let exact = !cutoff
        && !duplicate
        && first.is_some_and(|item| words(&item.text) == words(&trial.expected));
    CaseResult {
        id: &trial.id,
        cohort: &trial.cohort,
        pause_ms: trial.pause_ms,
        cutoff,
        exact,
        duplicate,
        final_ms: first
            .map(|item| item.delivered_at.duration_since(last_word).as_secs_f64() * 1000.0),
        predictions: observation.predictions,
        paired_requests: observation.paired_requests,
        overlaps: observation.overlaps,
        overlap_ms: observation.overlap_ms,
        last_word_sample: trial.last_word,
        pauses: observation.pauses,
        last_onset: observation.last_onset,
        last_segment: observation.last_segment,
    }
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

fn cpu_usec() -> Result<u64> {
    fs::read_to_string("/sys/fs/cgroup/cpu.stat")?
        .lines()
        .find_map(|line| line.strip_prefix("usage_usec "))
        .ok_or("cgroup v2 CPU usage unavailable")?
        .parse()
        .map_err(Into::into)
}

fn cgroup_value(name: &str) -> Result<u64> {
    Ok(fs::read_to_string(format!("/sys/fs/cgroup/{name}"))?
        .trim()
        .parse()?)
}

#[derive(Deserialize)]
struct ReportRow {
    id: String,
    cohort: String,
    pause_ms: u32,
    cutoff: bool,
    exact: bool,
    final_ms: Option<f64>,
    #[serde(default)]
    last_word_sample: Option<u64>,
    #[serde(default)]
    pauses: Option<Vec<PauseEvidence>>,
}

#[derive(Deserialize, Serialize)]
struct Summary {
    arm: String,
    #[serde(default)]
    endpoint_policy: Option<String>,
    fingerprint: String,
    count: usize,
    cpu_seconds: f64,
    wall_seconds: f64,
    peak_ram_bytes: u64,
    predictions: usize,
    paired_requests: usize,
    overlaps: usize,
    overlap_ms: f64,
}

fn read_report(path: &Path) -> Result<(Summary, HashMap<String, ReportRow>)> {
    let mut cases = HashMap::new();
    let mut summary: Option<Summary> = None;
    for line in fs::read_to_string(path)?.lines() {
        if let Some(case) = line.strip_prefix("case=") {
            let case: ReportRow = serde_json::from_str(case)?;
            if cases.insert(case.id.clone(), case).is_some() {
                return Err("duplicate case in report".into());
            }
        }
        if let Some(value) = line.strip_prefix("summary=") {
            if summary.replace(serde_json::from_str(value)?).is_some() {
                return Err("duplicate report summary".into());
            }
        }
    }
    let summary = summary.ok_or("replay did not finish")?;
    if summary.count != cases.len() {
        return Err("incomplete case report".into());
    }
    Ok((summary, cases))
}

#[derive(Default, Serialize)]
struct Outcomes {
    correct: usize,
    missing: usize,
    incorrect: usize,
    cutoff: usize,
}

impl Outcomes {
    fn add(&mut self, row: &ReportRow) {
        self.cutoff += row.cutoff as usize;
        self.correct += row.exact as usize;
        self.missing += row.final_ms.is_none() as usize;
        self.incorrect += (!row.exact && !row.cutoff && row.final_ms.is_some()) as usize;
    }
}

#[derive(Default)]
struct Comparison {
    baseline: Outcomes,
    smart_turn: Outcomes,
    baseline_ms: Vec<f64>,
    smart_turn_ms: Vec<f64>,
    delta_ms: Vec<f64>,
}

impl Comparison {
    fn add(&mut self, baseline: &ReportRow, smart: &ReportRow) -> Result<()> {
        if baseline.cohort != smart.cohort || baseline.pause_ms != smart.pause_ms {
            return Err("case metadata differs between arms".into());
        }
        self.baseline.add(baseline);
        self.smart_turn.add(smart);
        if baseline.exact && smart.exact {
            let base = baseline
                .final_ms
                .ok_or("correct baseline result is missing latency")?;
            let smart = smart
                .final_ms
                .ok_or("correct Smart Turn result is missing latency")?;
            self.baseline_ms.push(base);
            self.smart_turn_ms.push(smart);
            self.delta_ms.push(smart - base);
        }
        Ok(())
    }

    fn report(mut self) -> serde_json::Value {
        serde_json::json!({
            "baseline": self.baseline, "smart_turn": self.smart_turn,
            "paired_correct": self.delta_ms.len(),
            "baseline_p50_ms": percentile(&mut self.baseline_ms, 0.5),
            "baseline_p90_ms": percentile(&mut self.baseline_ms, 0.9),
            "smart_turn_p50_ms": percentile(&mut self.smart_turn_ms, 0.5),
            "smart_turn_p90_ms": percentile(&mut self.smart_turn_ms, 0.9),
            "paired_delta_p50_ms": percentile(&mut self.delta_ms, 0.5),
        })
    }
}

fn compare(baseline: &Path, smart: &Path) -> Result<()> {
    let (baseline_summary, baseline) = read_report(baseline)?;
    let (smart_summary, smart) = read_report(smart)?;
    if baseline_summary.arm != "baseline"
        || smart_summary.arm != "smart-turn"
        || baseline_summary.fingerprint != smart_summary.fingerprint
        || baseline.len() != smart.len()
        || baseline_summary.overlaps != 0
        || smart_summary.overlaps == 0
    {
        return Err("reports are not a matched baseline and Smart Turn comparison".into());
    }
    let mut overall = Comparison::default();
    let mut groups = BTreeMap::<String, Comparison>::new();
    for (id, baseline) in &baseline {
        let smart = smart.get(id).ok_or("case missing from Smart Turn report")?;
        let bucket = if baseline.pause_ms == 0 {
            "clean".into()
        } else {
            format!(
                "{}-{}ms",
                baseline.pause_ms / 500 * 500,
                baseline.pause_ms / 500 * 500 + 499
            )
        };
        overall.add(baseline, smart)?;
        groups
            .entry(format!("{}:{bucket}", baseline.cohort))
            .or_default()
            .add(baseline, smart)?;
    }
    let groups: BTreeMap<_, _> = groups
        .into_iter()
        .map(|(key, group)| (key, group.report()))
        .collect();
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "baseline_resources": baseline_summary, "smart_turn_resources": smart_summary,
            "all": overall.report(), "groups": groups,
        }))?
    );
    Ok(())
}

#[derive(Default)]
struct EarlyLane {
    new_cutoffs: Vec<String>,
    saved_ms: Vec<f64>,
}

impl EarlyLane {
    fn observe(
        &mut self,
        case: &ReportRow,
        last_word: u64,
        pauses: &[PauseEvidence],
        threshold: f32,
    ) {
        let mut saved = 0;
        let mut cutoff = false;
        for pause in pauses {
            let Some(cursor) = early_release_sample(pause, threshold) else {
                continue;
            };
            match pause.outcome {
                Some(PauseOutcome::Resumed {
                    cursor: resumed, ..
                }) => cutoff |= cursor < resumed,
                Some(PauseOutcome::Committed { cursor: committed }) if cursor < committed => {
                    cutoff |= cursor < last_word;
                    saved = saved.max(committed - cursor);
                }
                _ => (),
            }
        }
        if cutoff && !case.cutoff {
            self.new_cutoffs.push(case.id.clone());
        }
        if case.exact && !cutoff {
            self.saved_ms
                .push(samples_duration(saved as usize).as_secs_f64() * 1_000.0);
        }
    }

    fn report(mut self, threshold: f32) -> serde_json::Value {
        self.new_cutoffs.sort_unstable();
        serde_json::json!({
            "score_threshold": threshold,
            "new_cutoff_count": self.new_cutoffs.len(),
            "new_cutoff_cases": self.new_cutoffs,
            "correct_uncut_cases": self.saved_ms.len(),
            "faster_correct_cases": self.saved_ms.iter().filter(|ms| **ms > 0.0).count(),
            "potential_release_savings_p50_ms": percentile(&mut self.saved_ms, 0.5),
            "potential_release_savings_p90_ms": percentile(&mut self.saved_ms, 0.9),
        })
    }
}

fn early_release_sample(pause: &PauseEvidence, threshold: f32) -> Option<u64> {
    let score = pause.score?;
    let seen = pause.score_seen?;
    (score.probability >= threshold).then_some(seen.cursor)
}

fn sweep(report: &Path) -> Result<()> {
    let (summary, cases) = read_report(report)?;
    if summary.arm != "smart-turn" || !matches!(cases.len(), 58 | 64) {
        return Err("expected a finished Smart Turn development replay".into());
    }
    if summary.endpoint_policy.is_some() {
        return Err(
            "historical sweep requires a trace from before Smart Turn controlled commit".into(),
        );
    }
    let mut lanes: [EarlyLane; EARLY_SCORE_THRESHOLDS.len()] = Default::default();
    let mut scored_pauses = 0;
    let mut resumed_pauses = 0;
    let mut unresolved_pauses = 0;
    let mut scores_seen_before_resume = 0;
    let mut highest_seen_resumed_score: Option<f32> = None;
    for case in cases.values() {
        let last_word = case
            .last_word_sample
            .ok_or("replay lacks last-word evidence")?;
        let pauses = case
            .pauses
            .as_deref()
            .ok_or("replay lacks pause evidence")?;
        for pause in pauses {
            scored_pauses += usize::from(pause.score.is_some());
            unresolved_pauses += usize::from(pause.outcome.is_none());
            if matches!(pause.outcome, Some(PauseOutcome::Resumed { .. })) {
                resumed_pauses += 1;
                if let (Some(score), Some(_)) = (pause.score, pause.score_seen) {
                    scores_seen_before_resume += 1;
                    highest_seen_resumed_score = Some(
                        highest_seen_resumed_score
                            .map_or(score.probability, |highest| highest.max(score.probability)),
                    );
                }
            }
        }
        for (lane, threshold) in lanes.iter_mut().zip(EARLY_SCORE_THRESHOLDS) {
            lane.observe(case, last_word, pauses, threshold);
        }
    }
    let lanes: Vec<_> = lanes
        .into_iter()
        .zip(EARLY_SCORE_THRESHOLDS)
        .map(|(lane, threshold)| lane.report(threshold))
        .collect();
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "development_fixture_fingerprint": summary.fingerprint, "cases": cases.len(),
            "multilingual_controls": cases.len() == 64,
            "scored_pauses": scored_pauses, "resumed_pauses": resumed_pauses,
            "unresolved_pauses": unresolved_pauses,
            "scores_seen_before_resume": scores_seen_before_resume,
            "highest_seen_resumed_score": highest_seen_resumed_score,
            "acoustic_early_lane": lanes,
        }))?
    );
    Ok(())
}

fn percentile(values: &mut [f64], fraction: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let position = (values.len() - 1) as f64 * fraction;
    let start = values[position.floor() as usize];
    let end = values[position.ceil() as usize];
    Some(start + (end - start) * position.fract())
}

#[cfg(test)]
mod tests {
    use super::*;
    use turn_replay::{PauseScore, ScoreObservation};

    #[test]
    fn a_confident_score_before_resumption_would_cut_off_the_turn() {
        let pause = PauseEvidence {
            speech_end_sample: 16_000,
            prior_resumes: 0,
            prior_pause_samples: 0,
            voiced_samples: 16_000,
            score: Some(PauseScore {
                probability: 0.98846483,
                ready_after_candidate_ms: 20.0,
            }),
            score_seen: Some(ScoreObservation {
                cursor: 31_360,
                confirmed_silence: 12_800,
            }),
            outcome: Some(PauseOutcome::Resumed {
                cursor: 82_176,
                confirmed_silence: 66_176,
            }),
        };
        let case = ReportRow {
            id: "continued".into(),
            cohort: "original".into(),
            pause_ms: 4_136,
            cutoff: false,
            exact: true,
            final_ms: Some(4_360.0),
            last_word_sample: Some(90_000),
            pauses: None,
        };
        let mut lane = EarlyLane::default();
        lane.observe(&case, 90_000, std::slice::from_ref(&pause), 0.98);
        assert_eq!(lane.new_cutoffs, ["continued"]);
        assert!(lane.saved_ms.is_empty());
        let mut stricter = EarlyLane::default();
        stricter.observe(&case, 90_000, &[pause], 0.99);
        assert!(stricter.new_cutoffs.is_empty());
        assert_eq!(stricter.saved_ms, [0.0]);
    }

    #[test]
    fn an_unobserved_score_or_a_score_at_resumption_cannot_commit() {
        let mut pause = PauseEvidence {
            speech_end_sample: 16_000,
            prior_resumes: 0,
            prior_pause_samples: 0,
            voiced_samples: 16_000,
            score: Some(PauseScore {
                probability: 1.0,
                ready_after_candidate_ms: 20.0,
            }),
            score_seen: None,
            outcome: Some(PauseOutcome::Resumed {
                cursor: 31_360,
                confirmed_silence: 15_360,
            }),
        };
        assert_eq!(early_release_sample(&pause, 0.98), None);
        pause.score_seen = Some(ScoreObservation {
            cursor: 31_360,
            confirmed_silence: 12_800,
        });
        let case = ReportRow {
            id: "resumed".into(),
            cohort: "original".into(),
            pause_ms: 960,
            cutoff: false,
            exact: true,
            final_ms: Some(4_360.0),
            last_word_sample: Some(90_000),
            pauses: None,
        };
        let mut lane = EarlyLane::default();
        lane.observe(&case, 90_000, &[pause], 0.98);
        assert!(lane.new_cutoffs.is_empty());
        assert_eq!(lane.saved_ms, [0.0]);
    }

    #[test]
    fn fixture_validation_accepts_the_pinned_pause_distribution_only() {
        let fixture = |cohort: &str, pause_ms| Trial {
            id: "fixture".into(),
            cohort: cohort.into(),
            last_word: 10,
            expected: "Call Alex".into(),
            pause_ms,
            resume_sample: (pause_ms != 0).then_some(5),
            resume_samples: Vec::new(),
            group: None,
            language: None,
        };
        let mut trials = Vec::new();
        trials.extend((0..34).map(|_| fixture("original", 0)));
        trials.extend((0..12).map(|_| fixture("short_reply", 0)));
        for (pause, count) in [(1000, 4), (1500, 4), (2000, 3), (3000, 1)] {
            trials.extend((0..count).map(|_| fixture("natural_hold", pause)));
        }
        assert!(valid_case_set(&trials));
        trials.last_mut().unwrap().pause_ms = 1400;
        assert!(!valid_case_set(&trials));
    }

    #[test]
    fn delayed_prefix_still_counts_as_a_cutoff() {
        let trial = Trial {
            id: "test".into(),
            cohort: "natural_hold".into(),
            last_word: 10,
            expected: "Call Alex".into(),
            pause_ms: 2_000,
            resume_sample: Some(5),
            resume_samples: Vec::new(),
            group: None,
            language: None,
        };
        let now = Instant::now();
        let finals = vec![Final {
            delivered_at: now,
            end_sample: 4,
            text: "Call".into(),
        }];
        let result = score(&trial, now, finals, Observation::default());
        assert!(result.cutoff);
        assert!(!result.exact);
    }
}
