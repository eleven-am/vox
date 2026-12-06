use std::{
    collections::{BTreeMap, HashMap, HashSet},
    env,
    error::Error,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

use ort::{inputs, session::Session, value::Tensor};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::time::{sleep_until, timeout, Instant};
use vox_stt::{
    turn_replay::{self, Detector, Observation},
    Config, Limits, LiveEvent, LiveFormat, LiveSession, Stt, SAMPLE_RATE,
};
use wavekat_turn::{audio::PipecatSmartTurn, AudioFrame, AudioTurnDetector, TurnState};

const MODEL_HASH: &str = "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f";
const FRAME: usize = 320;
const TAIL: usize = SAMPLE_RATE as usize * 5;
const MAX_SPEECH: usize = SAMPLE_RATE as usize * 13;
const SMART_WINDOW: usize = SAMPLE_RATE as usize * 8;
const SMART_FEATURE_SHAPE: [usize; 3] = [1, 80, 800];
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
}

#[derive(Deserialize)]
struct Trial {
    id: String,
    cohort: String,
    last_word: usize,
    expected: String,
    #[serde(default)]
    pause_ms: u32,
    resume_sample: Option<u64>,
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
    final_ms: Option<f64>,
    predictions: usize,
    paired_requests: usize,
    overlaps: usize,
    overlap_ms: f64,
}

fn valid_case_set(trials: &[Trial]) -> bool {
    let original = trials.iter().filter(|trial| trial.cohort == "original").count();
    let short = trials.iter().filter(|trial| trial.cohort == "short_reply").count();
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
    original == 34 && short == 12 && trials.len() == original + short + holds.values().sum::<usize>()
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
            let detector = detector(model)?;
            let audio = read_pcm(input)?;
            let audio: Vec<_> = audio.into_iter().map(|sample| f32::from(sample) / 32768.0).collect();
            println!("{}", detector(&audio)?);
            Ok(())
        }
        [command, model, input] if command == Path::new("score-features") => {
            println!("{}", score_reference_features(model, input)?);
            Ok(())
        }
        [command, baseline, smart] if command == Path::new("compare") => compare(baseline, smart),
        [arm, fixtures, checkpoint, warmup, silero, worker, model] => {
            let arm = match arm.to_str() {
                Some("baseline") => Arm::Baseline,
                Some("smart-turn") => Arm::SmartTurn,
                _ => return Err("expected baseline or smart-turn".into()),
            };
            let cases = load_cases(fixtures)?;
            let detector = match arm {
                Arm::Baseline => None,
                Arm::SmartTurn => Some(detector(model)?),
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
            "or compare <baseline.log> <smart-turn.log>"
        )
        .into()),
    }
}

fn verify_model(model: &Path) -> Result<()> {
    let digest = format!("{:x}", Sha256::digest(fs::read(model)?));
    if digest != MODEL_HASH {
        return Err("Smart Turn checksum mismatch".into());
    }
    Ok(())
}

fn score_reference_features(model: &Path, path: &Path) -> Result<f32> {
    verify_model(model)?;
    let bytes = fs::read(path)?;
    if bytes.len() != SMART_FEATURE_SHAPE.iter().product::<usize>() * size_of::<f32>() {
        return Err("Smart Turn feature tensor has the wrong length".into());
    }
    let features: Vec<_> = bytes
        .chunks_exact(size_of::<f32>())
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    let mut session = Session::builder()?.with_intra_threads(1)?.commit_from_file(model)?;
    let input = Tensor::from_array((SMART_FEATURE_SHAPE, features))?;
    let outputs = session.run(inputs!["input_features" => input])?;
    let (_, values) = outputs
        .get("logits")
        .ok_or("Smart Turn returned no logits tensor")?
        .try_extract_tensor::<f32>()?;
    match values {
        [probability] if (0.0..=1.0).contains(probability) => Ok(*probability),
        _ => Err("Smart Turn returned an invalid probability".into()),
    }
}

fn detector(model: &Path) -> Result<Detector> {
    verify_model(model)?;
    let detector = Mutex::new(PipecatSmartTurn::from_file(model)?);
    Ok(Arc::new(move |audio| {
        let mut detector = detector.lock().unwrap();
        let audio = normalized_window(audio);
        detector.reset();
        detector.push_audio(&AudioFrame::new(audio.as_slice(), SAMPLE_RATE));
        let result = detector
            .predict()
            .map_err(|error| vox_stt::Error::Model(error.to_string()))?;
        completion_probability(result.state, result.confidence)
    }))
}

fn completion_probability(state: TurnState, confidence: f32) -> vox_stt::Result<f32> {
    if !confidence.is_finite() || !(0.5..=1.0).contains(&confidence) {
        return Err(vox_stt::Error::Model("invalid Smart Turn confidence".into()));
    }
    match state {
        TurnState::Finished => Ok(confidence),
        TurnState::Unfinished => Ok(1.0 - confidence),
        _ => Err(vox_stt::Error::Model(
            "Smart Turn returned no binary verdict".into(),
        )),
    }
}

fn normalized_window(audio: &[f32]) -> Vec<f32> {
    let tail = &audio[audio.len().saturating_sub(SMART_WINDOW)..];
    let mut padded = vec![0.0; SMART_WINDOW];
    padded[SMART_WINDOW - tail.len()..].copy_from_slice(tail);
    let mean =
        (padded.iter().map(|&sample| f64::from(sample)).sum::<f64>() / SMART_WINDOW as f64) as f32;
    let variance = (padded
        .iter()
        .map(|sample| f64::from((sample - mean).powi(2)))
        .sum::<f64>()
        / SMART_WINDOW as f64) as f32;
    let divisor = (variance + 1e-7).sqrt();
    padded.iter_mut().for_each(|sample| *sample = (*sample - mean) / divisor);
    padded
}

fn load_cases(root: &Path) -> Result<Cases> {
    let manifest = fs::read_to_string(root.join("manifest.jsonl"))?;
    let trials: Vec<Trial> = manifest
        .lines()
        .map(serde_json::from_str)
        .collect::<std::result::Result<_, _>>()?;
    let mut digest = Sha256::new();
    digest.update(manifest.as_bytes());
    let mut ids = HashSet::new();
    for trial in &trials {
        if !ids.insert(&trial.id)
            || trial.id.is_empty()
            || !trial.id.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
        {
            return Err("invalid or duplicate trial id".into());
        }
        digest.update(fs::read(root.join(format!("{}.wav", trial.id)))?);
    }
    if !valid_case_set(&trials) {
        return Err("incomplete benchmark fixtures".into());
    }
    Ok(Cases {
        trials,
        digest: format!("{:x}", digest.finalize()),
    })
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
    Ok(wav.samples::<i16>().collect::<std::result::Result<_, _>>()?)
}

async fn run(
    arm: Arm,
    root: &Path,
    cases: Cases,
    stt: &Stt,
    detector: Option<Detector>,
) -> Result<()> {
    let warmup = replay(root, stt, detector.clone(), &cases.trials[0]).await?;
    if warmup.final_ms.is_none() || (detector.is_some() && warmup.predictions == 0) {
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
    println!("summary={}", serde_json::json!({
        "arm": arm.name(), "fingerprint": cases.digest, "count": cases.trials.len(),
        "cpu_seconds": (cpu_usec()? - cpu_start) as f64 / 1e6,
        "wall_seconds": started.elapsed().as_secs_f64(),
        "peak_ram_bytes": cgroup_value("memory.peak")?, "predictions": observation.predictions,
        "paired_requests": observation.paired_requests, "overlaps": observation.overlaps,
        "overlap_ms": observation.overlap_ms,
    }));
    Ok(())
}

async fn replay<'a>(
    root: &Path,
    stt: &Stt,
    detector: Option<Detector>,
    trial: &'a Trial,
) -> Result<CaseResult<'a>> {
    let mut pcm = read_pcm(&root.join(format!("{}.wav", trial.id)))?;
    if pcm.len() != trial.last_word
        || trial.resume_sample.is_some_and(|sample| sample >= pcm.len() as u64)
    {
        return Err("fixture timestamps did not match audio".into());
    }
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
    let (_, finals) = timeout(Duration::from_secs(30), async { tokio::try_join!(send, receive) })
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

fn score(trial: &Trial, last_word: Instant, finals: Vec<Final>, observation: Observation) -> CaseResult<'_> {
    let cutoff = finals.iter().any(|item| item.delivered_at < last_word || trial.resume_sample.is_some_and(|resume| item.end_sample <= resume));
    let first = finals.iter().find(|item| item.delivered_at >= last_word);
    let exact = !cutoff && first.is_some_and(|item| words(&item.text) == words(&trial.expected));
    CaseResult {
        id: &trial.id, cohort: &trial.cohort, pause_ms: trial.pause_ms, cutoff, exact,
        final_ms: first.map(|item| item.delivered_at.duration_since(last_word).as_secs_f64() * 1000.0),
        predictions: observation.predictions, paired_requests: observation.paired_requests,
        overlaps: observation.overlaps, overlap_ms: observation.overlap_ms,
    }
}

fn words(text: &str) -> Vec<String> {
    text.to_ascii_lowercase().replace('’', "'")
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
        .map(|word| word.trim_matches('\''))
        .filter(|word| !word.is_empty())
        .map(str::to_owned)
        .collect()
}

fn cpu_usec() -> Result<u64> {
    fs::read_to_string("/sys/fs/cgroup/cpu.stat")?.lines()
        .find_map(|line| line.strip_prefix("usage_usec "))
        .ok_or("cgroup v2 CPU usage unavailable")?.parse().map_err(Into::into)
}

fn cgroup_value(name: &str) -> Result<u64> {
    Ok(fs::read_to_string(format!("/sys/fs/cgroup/{name}"))?.trim().parse()?)
}

#[derive(Deserialize)]
struct ReportRow {
    id: String,
    cohort: String,
    pause_ms: u32,
    cutoff: bool,
    exact: bool,
    final_ms: Option<f64>,
}

#[derive(Deserialize, Serialize)]
struct Summary {
    arm: String,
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
            let base = baseline.final_ms.ok_or("correct baseline result is missing latency")?;
            let smart = smart.final_ms.ok_or("correct Smart Turn result is missing latency")?;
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
    if baseline_summary.arm != "baseline" || smart_summary.arm != "smart-turn"
        || baseline_summary.fingerprint != smart_summary.fingerprint || baseline.len() != smart.len()
        || baseline_summary.overlaps != 0 || smart_summary.overlaps == 0
    {
        return Err("reports are not a matched baseline and Smart Turn comparison".into());
    }
    let mut overall = Comparison::default();
    let mut groups = BTreeMap::<String, Comparison>::new();
    for (id, baseline) in &baseline {
        let smart = smart.get(id).ok_or("case missing from Smart Turn report")?;
        let bucket = if baseline.pause_ms == 0 { "clean".into() } else { format!("{}-{}ms", baseline.pause_ms / 500 * 500, baseline.pause_ms / 500 * 500 + 499) };
        overall.add(baseline, smart)?;
        groups.entry(format!("{}:{bucket}", baseline.cohort)).or_default().add(baseline, smart)?;
    }
    let groups: BTreeMap<_, _> = groups.into_iter().map(|(key, group)| (key, group.report())).collect();
    println!("{}", serde_json::to_string_pretty(&serde_json::json!({
        "baseline_resources": baseline_summary, "smart_turn_resources": smart_summary,
        "all": overall.report(), "groups": groups,
    }))?);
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

    #[test]
    fn fixture_validation_accepts_the_pinned_pause_distribution_only() {
        let fixture = |cohort: &str, pause_ms| Trial {
            id: "fixture".into(),
            cohort: cohort.into(),
            last_word: 10,
            expected: "Call Alex".into(),
            pause_ms,
            resume_sample: (pause_ms != 0).then_some(5),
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
    fn unfinished_confidence_is_not_completion_probability() {
        assert!(completion_probability(TurnState::Unfinished, 0.9).unwrap() < 0.5);
        assert!(completion_probability(TurnState::Finished, 0.9).unwrap() > 0.5);
    }

    #[test]
    fn delayed_prefix_still_counts_as_a_cutoff() {
        let trial = Trial { id: "test".into(), cohort: "natural_hold".into(), last_word: 10, expected: "Call Alex".into(), pause_ms: 2_000, resume_sample: Some(5) };
        let now = Instant::now();
        let finals = vec![Final { delivered_at: now, end_sample: 4, text: "Call".into() }];
        let result = score(&trial, now, finals, Observation::default());
        assert!(result.cutoff);
        assert!(!result.exact);
    }
}
