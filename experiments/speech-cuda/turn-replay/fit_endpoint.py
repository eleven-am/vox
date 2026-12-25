import argparse
import json
import math
import re
import struct
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from scipy.optimize import minimize

RATE = 16_000
CONFIDENCE = 0.95
RIDGE = 0.1


@dataclass(frozen=True)
class Pause:
    group: str
    score: float
    prior_resumes: int
    prior_pause_samples: int
    voiced_samples: int
    entry: int
    horizon: int
    resumed_at: int | None
    labeled_long_hold: bool = False
    vad_end_from_last_word: int = 0

    def features(self):
        return (
            1.0,
            2.0 * self.score - 1.0,
            math.log1p(self.prior_resumes),
            math.log1p(self.prior_pause_samples / RATE),
            math.log1p(self.voiced_samples / RATE),
        )


@dataclass(frozen=True)
class Evidence:
    identities: dict[str, str]
    fingerprint: str
    pauses: tuple[Pause, ...]
    unmatched_annotated_resumptions: int


@dataclass(frozen=True)
class Model:
    prior: tuple[float, ...]
    log_scale: float
    log_shape: float

    def risk(self, pause, silence):
        survival, _, _ = survival_terms(silence, self.log_scale, self.log_shape)
        return sigmoid(dot(self.prior, pause.features()) + survival)


def identifier(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"missing or invalid {key}")
    return value


def samples(value, label):
    if type(value) is not int or not 0 <= value < 2**64:
        raise ValueError(f"invalid {label} sample count")
    return value


def identities(rows):
    result = {}
    for row in rows:
        trial, group = identifier(row, "id"), identifier(row, "group")
        if trial in result:
            raise ValueError(f"duplicate trial: {trial}")
        result[trial] = group
    if not result:
        raise ValueError("missing trial identities")
    return result


def clips_are_disjoint(partitions):
    used_ids, used_groups = {}, {}
    for name, clips in partitions.items():
        for value, seen, kind in ((clips, used_ids, "trial"), (clips.values(), used_groups, "group")):
            for entry in value:
                previous = seen.setdefault(entry, name)
                if previous != name:
                    raise ValueError(f"{kind} {entry} crosses {previous} and {name}")


def load_exclusions(path):
    return identities(excluded_recordings(path))


def excluded_recordings(path):
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "id" in row:
            yield row
            continue
        group = identifier(row, "group")
        recordings = row.get("recordings")
        if not isinstance(recordings, list) or not recordings:
            raise ValueError(f"{group}: missing excluded recordings")
        for recording in recordings:
            yield {"id": recording, "group": group}


def load_evidence(path):
    cases, summary = [], None
    for line in path.read_text().splitlines():
        if line.startswith("case="):
            if summary is not None:
                raise ValueError(f"{path}: trial appears after terminal summary")
            cases.append(json.loads(line.removeprefix("case=")))
        elif line.startswith("summary="):
            if summary is not None:
                raise ValueError(f"{path}: duplicate terminal summary")
            summary = json.loads(line.removeprefix("summary="))
    if not summary or summary.get("arm") != "collect" or summary.get("count") != len(cases):
        raise ValueError(f"{path}: missing or incomplete observe-only replay summary")
    fingerprint = summary.get("fingerprint", "")
    if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ValueError(f"{path}: invalid fixture fingerprint")
    case_ids = identities(cases)
    unmatched = []
    pauses = tuple(
        pause
        for case in sorted(cases, key=lambda row: row["id"])
        for pause in labeled_pauses(case, unmatched)
    )
    return Evidence(
        case_ids,
        fingerprint,
        pauses,
        sum(unmatched),
    )


def labeled_pauses(case, unmatched=None):
    trial = identifier(case, "id")
    try:
        yield from observed_pauses(case, unmatched)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{trial}: {error}") from error


def observed_pauses(case, unmatched):
    group = identifier(case, "group")
    last_word = samples(case["last_word_sample"], "last word")
    expected_resumes = list(case.get("resume_samples", []))
    if case.get("resume_sample") is not None:
        expected_resumes.append(case["resume_sample"])
    expected_resumes = {samples(resume, "labeled resumption") for resume in expected_resumes}
    cohort = case.get("cohort", "")
    excerpt = cohort.endswith("_latency_hold")
    ordinary = cohort.endswith("_latency_normal")
    if any(not 0 < resume < last_word for resume in expected_resumes):
        raise ValueError("labeled resumption is not inside the turn")
    previous_cursor = 0
    pauses = case["pauses"]
    for index, pause in enumerate(pauses):
        end = samples(pause["speech_end_sample"], "speech end")
        outcome = pause["outcome"]
        if not isinstance(outcome, dict) or len(outcome) != 1:
            raise ValueError("pause lacks a single observed outcome")
        label, boundary = next(iter(outcome.items()))
        cursor = samples(boundary["cursor"], "outcome cursor")
        if not previous_cursor <= end < cursor:
            raise ValueError("pause boundaries are out of order")
        previous_cursor = cursor
        labeled_long_hold = False
        if label == "resumed":
            if end >= last_word:
                raise ValueError("detected resumption follows the labeled last word")
            aligned = {resume for resume in expected_resumes if end <= resume <= cursor}
            expected_resumes -= aligned
            if excerpt:
                if not aligned:
                    continue
                labeled_long_hold = bool(aligned)
        elif label == "eof":
            if index != len(pauses) - 1 or cursor <= last_word:
                raise ValueError("final pause is not observed beyond the labeled last word")
            if excerpt:
                continue
        else:
            raise ValueError(f"{label} is a decision, not an observed pause outcome")
        score_seen = pause["score_seen"]
        if score_seen is None:
            continue
        score = pause["score"]["probability"]
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError("invalid Smart Turn probability")
        score_cursor = samples(score_seen["cursor"], "score cursor")
        entry = samples(score_seen["confirmed_silence"], "score silence")
        if not end <= score_cursor <= cursor or entry > score_cursor - end:
            raise ValueError("score was not observed inside the pause")
        horizon = samples(boundary["confirmed_silence"], "outcome silence")
        observed_duration = cursor - end
        event = observed_duration if label == "resumed" else None
        if horizon > observed_duration:
            raise ValueError("invalid confirmed pause duration")
        if horizon < entry or (event is not None and (score_cursor == cursor or horizon == 0)):
            continue
        if ordinary and event is not None:
            continue
        prior_resumes = samples(pause["prior_resumes"], "prior resumes")
        if prior_resumes >= 2**32:
            raise ValueError("prior resumes exceeds runtime representation")
        yield Pause(
            group,
            f32(score),
            prior_resumes,
            samples(pause["prior_pause_samples"], "prior pause"),
            samples(pause["voiced_samples"], "voiced"),
            entry,
            horizon,
            event,
            labeled_long_hold,
            end - last_word,
        )
    if expected_resumes:
        if unmatched is None:
            raise ValueError("labeled mid-turn resumption was not observed")
        unmatched.append(len(expected_resumes))
    if not pauses or label != "eof":
        raise ValueError("turn was not observed through its terminal pause")


def softplus(value):
    return max(0.0, value) + math.log1p(math.exp(-abs(value)))


def sigmoid(value):
    exp = math.exp(-abs(value))
    return 1.0 / (1.0 + exp) if value >= 0 else exp / (1.0 + exp)


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def survival_terms(silence, log_scale, log_shape):
    if not silence:
        return 0.0, 0.0, 0.0
    shape = math.exp(log_shape)
    log_odds = shape * (math.log(silence / RATE) - log_scale)
    mass = sigmoid(log_odds)
    return -softplus(log_odds), mass * shape, -mass * log_odds


def pause_likelihood(weights, pause):
    features = pause.features()
    log_scale, log_shape = weights[-2:]
    log_odds = dot(weights[:-2], features)
    entry_survival, entry_scale, entry_shape = survival_terms(pause.entry, log_scale, log_shape)
    conditional_odds = log_odds + entry_survival
    conditional_resume = sigmoid(conditional_odds)
    derivatives = [-conditional_resume * feature for feature in features]
    scale_derivative = -conditional_resume * entry_scale
    shape_derivative = -conditional_resume * entry_shape
    likelihood = -softplus(conditional_odds)
    if pause.resumed_at is not None:
        event_log_time = math.log(pause.resumed_at / RATE)
        shape = math.exp(log_shape)
        event_odds = shape * (event_log_time - log_scale)
        density = log_shape - event_log_time - softplus(event_odds) - softplus(-event_odds)
        likelihood += log_odds + density
        derivatives = [(1.0 - conditional_resume) * feature for feature in features]
        density_slope = 1.0 - 2.0 * sigmoid(event_odds)
        scale_derivative -= density_slope * shape
        shape_derivative += 1.0 + density_slope * event_odds
    return likelihood, (*derivatives, scale_derivative, shape_derivative)


def training_loss(weights, pauses):
    loss = RIDGE * dot(weights[1:], weights[1:]) / 2.0
    gradient = [0.0, *(RIDGE * weight for weight in weights[1:])]
    for pause in pauses:
        likelihood, derivative = pause_likelihood(weights, pause)
        loss -= likelihood
        gradient = [value - slope for value, slope in zip(gradient, derivative, strict=True)]
    count = len(pauses)
    return loss / count, [value / count for value in gradient]


def fit(pauses):
    resumed = [pause.resumed_at for pause in pauses if pause.resumed_at is not None]
    if not resumed or len(resumed) == len(pauses):
        raise ValueError("training requires both genuinely resumed and complete scored pauses")
    event_time = sum(math.log(silence / RATE) for silence in resumed) / len(resumed)
    weights = [0.0, 0.0, 0.0, 0.0, 0.0, event_time, 0.0]
    result = minimize(training_loss, weights, args=(pauses,), jac=True, method="BFGS", options={"gtol": 1e-7})
    if not result.success or not all(map(math.isfinite, result.x)):
        raise ValueError(f"endpoint survival fit did not converge: {result.message}")
    return Model(tuple(map(float, result.x[:-2])), *map(float, result.x[-2:]))


def f32(value):
    return struct.unpack("!f", struct.pack("!f", value))[0]


def previous_f32(value):
    bits = struct.unpack("!I", struct.pack("!f", value))[0]
    if bits <= 1:
        raise ValueError("no positive threshold protected the observed calibration resumptions")
    return struct.unpack("!f", struct.pack("!I", bits - 1))[0]


def earliest_release(model, pause, threshold):
    start, end = pause.entry, pause.horizon
    if f32(model.risk(pause, end)) > threshold:
        return None
    while start < end:
        midpoint = (start + end) // 2
        if f32(model.risk(pause, midpoint)) <= threshold:
            end = midpoint
        else:
            start = midpoint + 1
    return start


def calibrate(model, pauses):
    continuation_risks = defaultdict(list)
    finals = []
    for pause in pauses:
        if pause.resumed_at is None:
            finals.append(pause)
        else:
            continuation_risks[pause.group].append(f32(model.risk(pause, pause.horizon)))
    if not continuation_risks or not finals:
        raise ValueError("calibration requires both genuinely resumed and complete scored pauses")
    threshold = previous_f32(min(min(risks) for risks in continuation_risks.values()))
    independent_groups = len(continuation_risks)
    upper_bound = -math.expm1(math.log1p(-CONFIDENCE) / independent_groups)
    releases = [earliest_release(model, pause, threshold) for pause in finals]
    return {
        "max_resume_risk": threshold,
        "scored_resume_groups": independent_groups,
        "scored_resumes": sum(map(len, continuation_risks.values())),
        "scored_finals": len(finals),
        "finals_eligible_when_score_seen": sum(
            release == pause.entry for release, pause in zip(releases, finals, strict=True)
        ),
        "finals_eligible_by_eof": sum(release is not None for release in releases),
        "future_eligible_continuation_group_cutoff_upper_bound": upper_bound,
        "confidence": CONFIDENCE,
    }


def nearest_rank(values, percentile):
    return sorted(values)[math.ceil(len(values) * percentile) - 1]


def points(values):
    return {f"p{int(q * 100)}": nearest_rank(values, q) for q in (0.5, 0.9)}


def long_pause_cutoffs(model, holds, threshold):
    return sum(f32(model.risk(pause, pause.horizon)) <= threshold for pause in holds)


def last_word_to_eligible(pause, release):
    return release + pause.vad_end_from_last_word


def select_latency_policy(baseline, baseline_threshold, fitted, calibration, additional_models=()):
    ordinary = [pause for pause in calibration if pause.resumed_at is None]
    holds = [pause for pause in calibration if pause.labeled_long_hold]
    if not ordinary or not holds:
        raise ValueError("latency selection requires observable ordinary endings and labeled long holds")
    base_releases = [earliest_release(baseline, pause, baseline_threshold) for pause in ordinary]
    baseline_pairs = [
        (pause, release) for pause, release in zip(ordinary, base_releases, strict=True) if release is not None
    ]
    if not baseline_pairs:
        raise ValueError("baseline never released an ordinary turn in calibration")
    limits = points([last_word_to_eligible(pause, release) for pause, release in baseline_pairs])
    base_cutoffs = long_pause_cutoffs(baseline, holds, baseline_threshold)
    alternatives = []
    for model in (baseline, fitted, *additional_models):
        release_risks = [f32(model.risk(pause, pause.horizon)) for pause in holds]
        thresholds = {baseline_threshold, *(previous_f32(risk) for risk in release_risks if risk > 0)}
        thresholds.update(
            f32(model.risk(pause, target))
            for pause, _ in baseline_pairs
            for target in (pause.horizon, *(limit - pause.vad_end_from_last_word for limit in limits.values()))
            if pause.entry <= target <= pause.horizon
        )
        for threshold in sorted(thresholds):
            released = [earliest_release(model, pause, threshold) for pause, _ in baseline_pairs]
            if any(sample is None for sample in released):
                continue
            delays = [
                last_word_to_eligible(pause, release)
                for (pause, _), release in zip(baseline_pairs, released, strict=True)
            ]
            if any(delay < 0 for delay in delays):
                continue
            latency = points(delays)
            cutoffs = long_pause_cutoffs(model, holds, threshold)
            if cutoffs < base_cutoffs:
                alternatives.append((cutoffs, latency["p50"], latency["p90"], model, threshold, latency))
    summary = {
        "ordinary_scored": len(ordinary),
        "ordinary_paired": len(baseline_pairs),
        "long_holds_scored": len(holds),
        "long_hold_groups_scored": len({pause.group for pause in holds}),
        "baseline_cutoffs": base_cutoffs,
        "baseline_last_word_to_eligible_samples": limits,
    }
    feasible = [lane for lane in alternatives if all(lane[-1][key] <= limits[key] for key in limits)]
    if not feasible:
        fastest = min(alternatives, key=lambda lane: (lane[1], lane[2], lane[0]), default=None)
        if fastest is not None:
            summary["fastest_cutoff_reduction"] = {"cutoffs": fastest[0], "last_word_to_eligible_samples": fastest[-1]}
        return None, {**summary, "accepted": False}
    cutoffs, _, _, model, threshold, latency = min(feasible, key=lambda lane: lane[:3])
    return (model, threshold), {
        **summary,
        "accepted": True,
        "candidate_cutoffs": cutoffs,
        "candidate_last_word_to_eligible_samples": latency,
        "max_resume_risk": threshold,
    }


def f64_literal(value):
    """The shortest Rust literal that parses to the f64 `value`."""
    return float_literal(repr(float(value)))


def f32_literal(value):
    """The shortest Rust literal that parses to the f32 nearest `value`."""
    target = f32(value)
    for digits in range(1, 10):
        text = f"{value:.{digits}g}"
        if f32(float(text)) == target:
            return float_literal(text)
    raise ValueError(f"no f32 literal round-trips {value!r}")


def float_literal(text):
    if not math.isfinite(float(text)):
        raise ValueError(f"no Rust literal for the non-finite value {text}")
    return text if any(mark in text for mark in ".eE") else f"{text}.0"


def rust_source(model, threshold):
    prior = "\n".join(f"    {f64_literal(value)}," for value in model.prior)
    return f"""const PRIOR: [f64; 5] = [
{prior}
];
const LOG_SCALE: f64 = {f64_literal(model.log_scale)};
const LOG_SHAPE: f64 = {f64_literal(model.log_shape)};

pub(crate) const MAX_RESUME_RISK: f32 = {f32_literal(threshold)};

pub(crate) fn risk(
    smart_turn_score: f32,
    pause_samples: u64,
    prior_resumes: u32,
    prior_pause_samples: u64,
    voiced_samples: u64,
) -> f32 {{
    let rate = f64::from(crate::SAMPLE_RATE);
    let features = [
        1.0,
        2.0 * f64::from(smart_turn_score) - 1.0,
        f64::from(prior_resumes).ln_1p(),
        (prior_pause_samples as f64 / rate).ln_1p(),
        (voiced_samples as f64 / rate).ln_1p(),
    ];
    let prior: f64 = PRIOR
        .iter()
        .zip(features)
        .map(|(weight, value)| weight * value)
        .sum();
    let log_survival = if pause_samples == 0 {{
        0.0
    }} else {{
        let log_odds = LOG_SHAPE.exp() * ((pause_samples as f64 / rate).ln() - LOG_SCALE);
        -(log_odds.max(0.0) + (-log_odds.abs()).exp().ln_1p())
    }};
    let log_odds = prior + log_survival;
    let exp = (-log_odds.abs()).exp();
    if log_odds >= 0.0 {{
        (1.0 / (1.0 + exp)) as f32
    }} else {{
        (exp / (1.0 + exp)) as f32
    }}
}}"""


def main():
    parser = argparse.ArgumentParser(description="Fit a causal endpoint survival policy from observe-only replay logs")
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--locked", required=True, type=Path)
    parser.add_argument("--holdout", required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--additional-training", type=Path)
    parser.add_argument("--format", choices=("json", "rust"), default="json")
    args = parser.parse_args()
    try:
        training = load_evidence(args.train)
        calibration = load_evidence(args.calibration)
        if training.fingerprint == calibration.fingerprint:
            raise ValueError("training and calibration have the same fixture fingerprint")
        partitions = {
            "training": training.identities,
            "calibration": calibration.identities,
            "locked": load_exclusions(args.locked),
            "holdout": load_exclusions(args.holdout),
        }
        supplemental = None
        if args.additional_training:
            if not args.baseline:
                raise ValueError("additional training requires latency selection")
            supplemental = load_evidence(args.additional_training)
            partitions["additional training"] = supplemental.identities
        clips_are_disjoint(partitions)
        model = fit(training.pauses)
        if args.baseline:
            baseline = json.loads(args.baseline.read_text())
            source = baseline["model"]
            incumbent = Model(tuple(source["prior"]), source["log_scale"], source["log_shape"])
            extra = (fit(supplemental.pauses + training.pauses),) if supplemental else ()
            chosen, report = select_latency_policy(
                incumbent, f32(baseline["calibration"]["max_resume_risk"]), model, calibration.pauses, extra
            )
            if chosen is not None:
                model, _ = chosen
            elif args.format == "rust":
                raise ValueError("no candidate improved long-hold cutoffs without slowing ordinary turns")
        else:
            report = calibrate(model, calibration.pauses)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.format == "rust":
        print(rust_source(model, report["max_resume_risk"]))
    else:
        print(
            json.dumps(
                {
                    "training_fingerprint": training.fingerprint,
                    "calibration_fingerprint": calibration.fingerprint,
                    "training_scored_pauses": len(training.pauses),
                    "training_unmatched_annotated_resumptions": training.unmatched_annotated_resumptions,
                    "calibration_unmatched_annotated_resumptions": calibration.unmatched_annotated_resumptions,
                    "model": model.__dict__,
                    "calibration": report,
                },
                indent=2,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
