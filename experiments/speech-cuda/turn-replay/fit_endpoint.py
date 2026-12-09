import argparse
import hashlib
import json
import math
import re
import struct
import time
from collections import defaultdict
from dataclasses import dataclass, replace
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
    trial_id: str = ""
    end_sample: int = 0
    text_score: float | None = None
    text_entry: int | None = None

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
    pcm_hashes: dict[str, str] | None = None
    english_ids: frozenset[str] | None = None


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


def load_evidence(path, include_internal_pauses=False):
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
        for pause in labeled_pauses(case, unmatched, include_internal_pauses)
    )
    return Evidence(
        case_ids,
        fingerprint,
        pauses,
        sum(unmatched),
        {row["id"]: row["pcm_sha256"] for row in cases if "pcm_sha256" in row},
        frozenset(row["id"] for row in cases if row.get("language") == "en"),
    )


def labeled_pauses(case, unmatched=None, include_internal_pauses=False):
    trial = identifier(case, "id")
    try:
        yield from observed_pauses(case, unmatched, include_internal_pauses)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{trial}: {error}") from error


def observed_pauses(case, unmatched, include_internal_pauses):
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
                if not aligned and not include_internal_pauses:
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
        if ordinary and event is not None and not include_internal_pauses:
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
            case["id"],
            end,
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


class FlashTurn:
    def __init__(self, directory):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model = Path(__file__).with_name("fixtures.json")
        for name, digest in json.loads(model.read_text())["text_endpoint"]["files"].items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"{name}: text endpoint checksum mismatch")
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(96, strategy="longest_first")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(directory / "flash-turn.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def score(self, text):
        import numpy as np

        normalized = re.sub(r"[^\w\s]", "", text, flags=re.UNICODE)
        if text.rstrip().endswith("?"):
            normalized += "?"
        encoding = self.tokenizer.encode("turn", normalized)
        logits = self.session.run(
            ["logits"],
            {
                "input_ids": np.asarray([encoding.ids], dtype=np.int64),
                "attention_mask": np.asarray([encoding.attention_mask], dtype=np.int64),
            },
        )[0]
        if logits.shape != (1, 5) or not np.isfinite(logits).all():
            raise ValueError("invalid Flash Turn model result")
        return f32(sigmoid(float(logits[0, 1]) - float(logits[0, 0])))


def load_preview_evidence(path):
    partitions, active = {}, None
    for line in path.read_text().splitlines():
        if not line.startswith("VOX_TEXT "):
            continue
        row = json.loads(line.removeprefix("VOX_TEXT "))
        if "fixtures" in row:
            split = row["split"]
            if active is not None or split in partitions or row.get("previews") is not True:
                raise ValueError("unexpected text collection start")
            active = split
            partitions[active] = {}
        elif "completed" in row:
            if active != row["split"] or row["completed"] != len(partitions[active]):
                raise ValueError("incomplete preview collection")
            active = None
        else:
            if active is None or row["id"] in partitions[active]:
                raise ValueError("unexpected or duplicate preview observation")
            partitions[active][row["id"]] = row
    if active is not None or partitions.keys() != {"fit", "validation"}:
        raise ValueError("text collection must contain complete fit and validation splits only")
    return partitions


def attach_preview_scores(evidence, rows, scorer):
    scored, inference_ms = [], []
    pauses_by_trial = defaultdict(list)
    for pause in evidence.pauses:
        pauses_by_trial[pause.trial_id].append(pause)
    if not rows.keys() <= evidence.identities.keys():
        raise ValueError("preview trials are not in the native acoustic evidence")
    if evidence.english_ids is not None and rows.keys() != evidence.english_ids:
        raise ValueError("preview collection is missing planned English trials")
    for trial_id, row in rows.items():
        last_word = samples(row["last_word_sample"], "text replay last word")
        if evidence.pcm_hashes is not None:
            fingerprint = evidence.pcm_hashes.get(trial_id, "")
            if not re.fullmatch(r"[a-f0-9]{64}", fingerprint):
                raise ValueError(f"{trial_id}: missing or invalid native PCM fingerprint")
            if row.get("pcm_sha256") != fingerprint:
                raise ValueError(f"{trial_id}: text and acoustic PCM differ")
        for pause in pauses_by_trial[trial_id]:
            if pause.end_sample - last_word != pause.vad_end_from_last_word:
                raise ValueError(f"{trial_id}: text and acoustic sample clocks differ")
            previews = [p for p in row["previews"] if p["end_ms"] == pause.end_sample * 1000 // RATE]
            if len(previews) > 1:
                raise ValueError(f"{trial_id}: ambiguous text for the same pause")
            if not previews or not previews[0]["text"].strip():
                scored.append(pause)
                continue
            if previews[0].get("preceding_commit") is not False:
                scored.append(pause)
                continue
            arrival = round(previews[0]["received_ms"] * RATE / 1000) - pause.vad_end_from_last_word
            entry = max(pause.entry, arrival)
            if entry > pause.horizon:
                scored.append(pause)
                continue
            started = time.perf_counter_ns()
            score = scorer.score(previews[0]["text"])
            inference_ms.append((time.perf_counter_ns() - started) / 1e6)
            adjusted = replace(pause, text_entry=entry, text_score=score)
            scored.append(adjusted)
    return scored, inference_ms


@dataclass(frozen=True)
class TextPolicy:
    incumbent: Model
    intercept: float
    weight: float

    def risk(self, pause, silence):
        if pause.text_score is None:
            return self.incumbent.risk(pause, silence)
        prior = dot(self.incumbent.prior, pause.features())
        survival, _, _ = survival_terms(silence, self.incumbent.log_scale, self.incumbent.log_shape)
        return sigmoid(prior + survival + self.intercept + self.weight * (1 - 2 * pause.text_score))


def fit_text_policy(incumbent, pauses, text_weight=True):
    observations = [p for p in pauses if p.text_score is not None]
    if not any(p.labeled_long_hold for p in observations) or not any(p.resumed_at is None for p in observations):
        raise ValueError("text fit requires observed endings and long holds")

    fitted = minimize(
        text_training_loss,
        (0.0, 0.0),
        args=(incumbent, observations),
        method="L-BFGS-B",
        bounds=((None, None), (0, None if text_weight else 0)),
    )
    if not fitted.success or not all(map(math.isfinite, fitted.x)):
        raise ValueError(f"text endpoint fit failed: {fitted.message}")
    return TextPolicy(incumbent, *map(float, fitted.x))


def text_training_loss(weights, incumbent, observations):
    policy = TextPolicy(incumbent, *weights)
    total = RIDGE * sum(w * w for w in weights) / 2
    for pause in observations:
        probability = policy.risk(pause, pause.text_entry)
        event_probability = probability if pause.resumed_at is not None else 1 - probability
        total -= math.log(max(event_probability, 1e-15))
    return total / len(observations)


def text_calibration(incumbent, threshold, training, calibration, preview_rows, scorer):
    scorer.score("Are we ready?")
    fitted, training_ms = attach_preview_scores(training, preview_rows["fit"], scorer)
    observed, calibration_ms = attach_preview_scores(calibration, preview_rows["validation"], scorer)
    baseline = [p for p in observed if p.resumed_at is None]
    holds = [p for p in observed if p.resumed_at is not None]
    long_holds = [p for p in holds if p.labeled_long_hold]
    counts = {
        "ordinary_available": len(baseline),
        "ordinary_with_text": sum(p.text_score is not None for p in baseline),
        "long_holds": len(long_holds),
        "fit_text_long_holds": sum(p.labeled_long_hold and p.text_score is not None for p in fitted),
        "validation_text_long_holds": sum(p.text_score is not None for p in long_holds),
    }
    if not all(counts[key] for key in ("ordinary_with_text", "fit_text_long_holds", "validation_text_long_holds")):
        return {
            "accepted": False,
            "reason": "No usable preview for at least one required pace cohort",
            **counts,
        }
    policy = fit_text_policy(incumbent, fitted)
    control = fit_text_policy(incumbent, fitted, text_weight=False)
    times = points(training_ms + calibration_ms)
    cpu_budget = math.ceil(times["p90"] * RATE / 1000)
    pairs = paired_text_pauses(baseline, incumbent, policy, threshold, cpu_budget)
    base_cutoffs = pause_cutoffs(holds, incumbent, threshold)
    text_cutoffs = pause_cutoffs(holds, incumbent, threshold, policy, cpu_budget)
    control_cutoffs = pause_cutoffs(holds, incumbent, threshold, control, cpu_budget)
    _, control_latency = (
        points(values)
        for values in zip(*paired_text_pauses(baseline, incumbent, control, threshold, cpu_budget), strict=True)
    )
    without, with_text = (points(values) for values in zip(*pairs, strict=True))
    new_cutoffs = sorted(text_cutoffs - base_cutoffs)
    beats_control = (
        not text_cutoffs - control_cutoffs
        and with_text["p50"] <= control_latency["p50"]
        and with_text["p90"] <= control_latency["p90"]
        and (text_cutoffs < control_cutoffs or with_text != control_latency)
    )
    return {
        "accepted": (
            with_text["p50"] < without["p50"]
            and with_text["p90"] <= without["p90"]
            and not new_cutoffs
            and len(text_cutoffs) < len(base_cutoffs)
            and policy.weight > 0
            and beats_control
            and bool(training.pcm_hashes)
            and bool(calibration.pcm_hashes)
        ),
        "pcm_identity_verified": bool(training.pcm_hashes) and bool(calibration.pcm_hashes),
        "baseline_last_word_to_eligible_samples": without,
        "text_last_word_to_eligible_samples": with_text,
        "ordinary_paired": len(pairs),
        **counts,
        "baseline_cutoffs": len(base_cutoffs),
        "text_cutoffs": len(text_cutoffs),
        "new_cutoffs": new_cutoffs,
        "intercept_only_cutoffs": len(control_cutoffs),
        "intercept_only_last_word_to_eligible_samples": control_latency,
        "beats_intercept_only": beats_control,
        "cpu_score_ms": times,
        "intercept": policy.intercept,
        "weight": policy.weight,
    }


def pause_cutoffs(pauses, incumbent, threshold, text_policy=None, cpu_budget=0):
    return {
        (pause.trial_id, pause.end_sample)
        for pause in pauses
        if release_with_text(pause, incumbent, threshold, text_policy, cpu_budget) is not None
    }


def release_with_text(pause, incumbent, threshold, text_policy, cpu_budget):
    baseline = earliest_release(incumbent, pause, threshold)
    if text_policy is None or pause.text_score is None:
        return baseline
    ready = pause.text_entry + cpu_budget
    if ready > pause.horizon or (baseline is not None and baseline < ready):
        return baseline
    return earliest_release(text_policy, replace(pause, entry=ready), threshold)


def paired_text_pauses(ordinary, baseline, policy, threshold, cpu_budget):
    pairs = []
    for pause in ordinary:
        original = earliest_release(baseline, pause, threshold)
        if original is None:
            continue
        candidate = release_with_text(pause, baseline, threshold, policy, cpu_budget)
        if candidate is None:
            raise ValueError(f"{pause.trial_id}: text policy lost a baseline final")
        pairs.append((last_word_to_eligible(pause, original), last_word_to_eligible(pause, candidate)))
    if not pairs:
        raise ValueError("no paired ordinary turns had usable baseline evidence")
    return pairs


def rust_source(model, threshold):
    prior = "\n".join(f"    {value:.17e}," for value in model.prior)
    return f"""const PRIOR: [f64; 5] = [
{prior}
];
const LOG_SCALE: f64 = {model.log_scale:.17e};
const LOG_SHAPE: f64 = {model.log_shape:.17e};

pub(crate) const MAX_RESUME_RISK: f32 = {threshold:.17e};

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
    parser.add_argument("--previews", type=Path)
    parser.add_argument("--text-model", type=Path)
    parser.add_argument("--format", choices=("json", "rust"), default="json")
    args = parser.parse_args()
    try:
        text_mode = args.previews is not None or args.text_model is not None
        if text_mode and (not args.previews or not args.text_model or not args.baseline or args.format != "json"):
            raise ValueError("text calibration requires --previews, --text-model, --baseline, and JSON output")
        training = load_evidence(args.train, include_internal_pauses=text_mode)
        calibration = load_evidence(args.calibration, include_internal_pauses=text_mode)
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
        if text_mode:
            baseline = json.loads(args.baseline.read_text())
            source = baseline["model"]
            incumbent = Model(tuple(source["prior"]), source["log_scale"], source["log_shape"])
            report = text_calibration(
                incumbent,
                f32(baseline["calibration"]["max_resume_risk"]),
                training,
                calibration,
                load_preview_evidence(args.previews),
                FlashTurn(args.text_model),
            )
            print(json.dumps(report, indent=2, allow_nan=False))
            return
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
