import argparse
import hashlib
import io
import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from replay_fixtures import LEADING_SAMPLES, RATE, load_trials

MAX_TRIAL_SAMPLES = RATE * 12
MIN_SPEECH_PEAK_PCM = 32
PAUSES_MS = (500, 700, 1000, 1500, 2000, 2500, 3000)
FIXTURE_PLAN = Path(__file__).with_name("turn-replay") / "fixtures.json"
SOURCE_DATASET = "livekit/eot-bench-data"
SOURCE_REVISION = "ae834af9e9bddf73d1f550c190aaeb99bf31f523"
FRESH_CASES = {
    "en_clean": [
        ("short-v4-validation-2043-p4354", "Okay."),
        ("short-v4-validation-2237-p4969", "Okay."),
        ("short-v4-validation-2408-p5479", "Okay."),
        ("short-v4-validation-2583-p5894", "Okay."),
    ],
    "en_hold": [
        ("en__448_63__user_turn_003", "For march fourteenth leaving march eighteenth."),
        ("en__465_62__user_turn_007", "Sure, it's eight one three six three zero one zero eight nine."),
    ],
    "es_clean": [
        ("es__1015", "es correcto entonces quedaría todo listo para poder ir el martes a las 3 de la tarde"),
        ("es__1018", "El registro se hizo bajo mi nombre Camila Avan."),
        ("es__1009", "Claro que sí, mi número es el más 52 64 1480 1480"),
    ],
    "es_hold": [
        ("es__1215", "Sí, perfecto, detendré acá en suelto. Muchas gracias."),
        (
            "es__1268",
            "modelo a ver es un tp link es la marca el modelo no sé la verdad "
            "pero si me das un segundo te lo puedo verificar",
        ),
        ("es__1369", "Si, anota es INV533 -05 -058"),
    ],
    "fr_clean": [
        ("fr__3079", "Non, le dernier numéro c 'est 37 et pas 07."),
        ("fr__3080", "Oui, je vous remercie Jean -Pierre et à jeudi prochain. Au revoir."),
        ("fr__3076", "Ce serait pour jeudi, midi, de préférence à 12h30 si possible."),
    ],
    "fr_hold": [
        ("fr__3105", "Oui, donc vous pouvez m 'écrire à Florian .boucher, 161 à RobaseSFR .fr"),
        ("fr__3122", "non merci bonsoir bonne journée"),
        (
            "fr__3139",
            "Pour 20h, je suis un des 6, je sais pas trop, peut -être la cloche, "
            "la sauce, non la sauce, je pense la sauce, on est dans la sauce.",
        ),
    ],
}


def reference_words(row):
    return " ".join(word["word"].strip() for word in row["words"])


def source_group(recording):
    if "__user_turn_" in recording:
        return recording.split("__user_turn_", 1)[0]
    head, separator, suffix = recording.rpartition("-p")
    return head if separator and suffix.isdigit() else recording


def write_group_exclusions(path, recordings):
    groups = {}
    for recording in recordings:
        groups.setdefault(source_group(recording), []).append(recording)
    with path.open("w") as manifest:
        for group, sources in sorted(groups.items()):
            manifest.write(
                json.dumps(
                    {
                        "group": group,
                        "recordings": sorted(sources),
                        "dataset": SOURCE_DATASET,
                        "revision": SOURCE_REVISION,
                    }
                )
                + "\n"
            )


def read_excluded_groups(paths):
    groups = set()
    for path in paths:
        if path.exists():
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if row["dataset"] != SOURCE_DATASET or row["revision"] != SOURCE_REVISION:
                    raise ValueError(f"stale exclusion identity: {path}")
                groups.add(row["group"])
    return groups


def natural_rows(paths):
    buckets = json.loads(FIXTURE_PLAN.read_text())["natural_holds"]
    hold_targets = {bucket["min_pause_ms"]: bucket["count"] for bucket in buckets}
    hold_counts = dict.fromkeys(hold_targets, 0)
    short_count = 0
    columns = ["id", "audio", "duration", "silence_spans", "words", "cohort"]
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
            for row in batch.to_pylist():
                if not row["words"] or not row["silence_spans"] or row["duration"] > 12:
                    continue
                endpoint = row["silence_spans"][-1]
                if endpoint["label"] != "eot" or not reference_words(row):
                    continue
                holds = [span for span in row["silence_spans"] if span["label"] == "hold"]
                if row["cohort"] == "short_turns" and short_count < 12 and len(row["words"]) <= 4 and not holds:
                    short_count += 1
                    yield row, None
                    continue
                eligible = [span for span in holds if 1 <= span["end"] - span["start"] <= 3]
                if not eligible:
                    continue
                hold = max(eligible, key=lambda span: span["end"] - span["start"])
                duration = round((hold["end"] - hold["start"]) * 1000)
                bucket = min(2500, duration // 500 * 500)
                if hold_counts[bucket] < hold_targets[bucket]:
                    hold_counts[bucket] += 1
                    yield row, hold
            if short_count == 12 and hold_counts == hold_targets:
                return
    if short_count != 12 or hold_counts != hold_targets:
        raise ValueError(f"insufficient EOT-Bench coverage: short={short_count}, holds={hold_counts}")


def natural_pcm(row):
    audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float64", always_2d=True)
    if not np.isfinite(audio).all():
        raise ValueError(f"non-finite audio: {row['id']}")
    bounded = np.clip(audio, -1.0, 32767 / 32768)
    pcm = np.rint(bounded * 32768).astype("<i2")
    if rate == RATE and pcm.shape[1] == 1:
        return pcm[:, 0]
    source = pcm.astype("<i2", copy=False).tobytes()
    output = subprocess.run(
        [
            "sox",
            "-D",
            "-r",
            str(rate),
            "-b",
            "16",
            "-e",
            "signed-integer",
            "-L",
            "-c",
            str(pcm.shape[1]),
            "-t",
            "raw",
            "-",
            "-r",
            str(RATE),
            "-c",
            "1",
            "-t",
            "raw",
            "-",
        ],
        input=source,
        check=True,
        capture_output=True,
    )
    return np.frombuffer(output.stdout, dtype="<i2")


def multilingual_rows(path, language):
    complete = []
    natural_hold = None
    columns = ["id", "audio", "duration", "silence_spans", "words", "language"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
        for row in batch.to_pylist():
            if row["language"] != language or not row["words"] or not row["silence_spans"]:
                continue
            endpoint = row["silence_spans"][-1]
            if endpoint["label"] != "eot":
                continue
            end = endpoint["start"]
            holds = [span for span in row["silence_spans"] if span["label"] == "hold"]
            if not holds and 1 <= end <= 3 and 3 <= len(row["words"]) <= 9 and len(complete) < 2:
                complete.append(row)
            if 3 <= end <= 10:
                eligible = [span for span in holds if 1000 <= hold_duration_ms(span) <= 3500]
                if eligible:
                    longest = max(eligible, key=hold_duration_ms)
                    if natural_hold is None or hold_duration_ms(longest) > hold_duration_ms(natural_hold[1]):
                        natural_hold = row, longest
    if len(complete) == 2 and natural_hold is not None:
        return complete, natural_hold
    raise ValueError(f"insufficient natural {language} endpoint coverage in {path.name}")


def hold_duration_ms(span):
    return round(1000 * (span["end"] - span["start"]))


def last_word_sample(row, pcm):
    return min(len(pcm), round(row["silence_spans"][-1]["start"] * RATE))


def save_multilingual(target, manifest, language, path):
    complete, (paused, hold) = multilingual_rows(path, language)
    opening, continuation = complete
    prefix = natural_pcm(opening)
    prefix = prefix[: last_word_sample(opening, prefix)]
    suffix = natural_pcm(continuation)
    suffix = suffix[: last_word_sample(continuation, suffix)]
    prefix_text = reference_words(opening)
    complete_id = f"eot-multilingual-{opening['id']}"
    save(target, manifest, complete_id, f"{language}_complete", prefix, len(prefix), prefix_text)
    pause_ms = 3000
    pause = np.zeros(pause_ms * RATE // 1000, dtype="<i2")
    paired = np.concatenate((prefix, pause, suffix))
    save(
        target,
        manifest,
        f"{complete_id}-continue",
        f"{language}_paired",
        paired,
        len(paired),
        f"{prefix_text} {reference_words(continuation)}",
        {"pause_ms": pause_ms, "resume_sample": len(prefix) + len(pause)},
    )
    pcm = natural_pcm(paused)
    save(
        target,
        manifest,
        f"eot-multilingual-{paused['id']}",
        f"{language}_natural_hold",
        pcm,
        last_word_sample(paused, pcm),
        reference_words(paused),
        {"pause_ms": hold_duration_ms(hold), "resume_sample": round(hold["end"] * RATE)},
    )
    return {opening["id"], continuation["id"], paused["id"]}


def save_holdout(target, manifest, language, paths, locked):
    candidates = {"complete": [], "natural_hold": []}
    columns = ["id", "silence_spans", "words"]
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
            for row in batch.to_pylist():
                spans = row["silence_spans"]
                if row["id"] in locked or not row["words"] or not spans:
                    continue
                endpoint = spans[-1]
                if endpoint["label"] != "eot" or not 1 <= endpoint["start"] <= 10:
                    continue
                holds = [span for span in spans if span["label"] == "hold"]
                eligible = [span for span in holds if 500 <= hold_duration_ms(span) <= 4150]
                if eligible:
                    candidate = max(eligible, key=hold_duration_ms)
                    if all(hold_duration_ms(span) <= 4150 for span in holds):
                        candidates["natural_hold"].append((row, candidate))
                elif not holds:
                    candidates["complete"].append((row, None))
    selected_by_id = {}
    for cohort, rows in candidates.items():
        rows.sort(key=lambda item: hashlib.sha256(item[0]["id"].encode()).digest())
        if cohort == "natural_hold":
            longest = sorted(rows, key=lambda item: -hold_duration_ms(item[1]))[:3]
            long_ids = {row["id"] for row, _ in longest}
            remainder = [item for item in rows if item[0]["id"] not in long_ids]
            selected = longest + remainder[:6]
        else:
            selected = rows[:9]
        if len(selected) != 9:
            raise ValueError(f"{language}: insufficient held-out {cohort} turns")
        for row, pause in selected:
            selected_by_id[row["id"]] = cohort, row, pause
    selected_ids = set(selected_by_id)
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["id", "audio"]):
            for audio in batch.to_pylist():
                item = selected_by_id.pop(audio["id"], None)
                if item is None:
                    continue
                cohort, row, pause = item
                pcm = natural_pcm(audio)
                hold = (
                    {"pause_ms": hold_duration_ms(pause), "resume_sample": round(pause["end"] * RATE)}
                    if pause
                    else None
                )
                save(
                    target,
                    manifest,
                    f"holdout-{language}-{row['id']}",
                    f"{language}_{cohort}",
                    pcm,
                    last_word_sample(row, pcm),
                    reference_words(row),
                    hold,
                )
            if not selected_by_id:
                return selected_ids
    raise ValueError(f"{language}: missing held-out audio: {sorted(selected_by_id)}")


def rows_by_id(paths, wanted):
    found = {}
    columns = ["id", "audio", "silence_spans", "words", "language"]
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
            for row in batch.to_pylist():
                if row["id"] in wanted:
                    found[row["id"]] = row
            if len(found) == len(wanted):
                return found
    return found


def select_fresh(paths_by_language, excluded_groups):
    wanted = {recording for candidates in FRESH_CASES.values() for recording, _ in candidates}
    available = {}
    for language, paths in paths_by_language:
        for recording, row in rows_by_id(paths, wanted).items():
            available[recording] = language, row
    selected = {}
    selected_groups = set()
    for role, candidates in FRESH_CASES.items():
        for recording, expected in candidates:
            item = available.get(recording)
            group = source_group(recording)
            if item is None or group in excluded_groups or group in selected_groups:
                continue
            language, row = item
            if reference_words(row) != expected or row["silence_spans"][-1]["label"] != "eot":
                raise ValueError(f"reviewed fresh source changed: {recording}")
            all_holds = [span for span in row["silence_spans"] if span["label"] == "hold"]
            holds = [span for span in all_holds if 1000 <= hold_duration_ms(span) <= 3000]
            valid_pause = bool(holds) if role.endswith("_hold") else not all_holds
            if not valid_pause:
                raise ValueError(f"reviewed fresh pause label changed: {recording}")
            selected[role] = language, row
            selected_groups.add(group)
            break
        else:
            raise ValueError(f"no disjoint reviewed source remains for fresh role {role}")
    return selected


def save_fresh(target, paths_by_language, excluded_groups):
    selected = select_fresh(paths_by_language, excluded_groups)
    identities = []
    with (target / "adaptive.jsonl").open("w") as manifest:
        for role, (language, row) in selected.items():
            recording = row["id"]
            scenario = f"adaptive-{role}-{recording}"
            pcm = natural_pcm(row)
            last_word = last_word_sample(row, pcm)
            holds = [
                span
                for span in row["silence_spans"]
                if span["label"] == "hold" and 1000 <= hold_duration_ms(span) <= 3000
            ]
            hold = max(holds, key=hold_duration_ms) if holds else None
            pause = (
                {
                    "pause_ms": hold_duration_ms(hold),
                    "resume_sample": round(hold["end"] * RATE),
                }
                if hold
                else None
            )
            label = "hold" if hold else "clean"
            cohort = f"{language}_adaptive_{label}"
            save(target, manifest, scenario, cohort, pcm, last_word, reference_words(row), pause)
            identities.append(
                {
                    "id": scenario,
                    "group": source_group(recording),
                    "recording": recording,
                    "language": language,
                    "role": "ack" if role == "en_clean" else "sentence",
                    "label": label,
                    "dataset": SOURCE_DATASET,
                    "revision": SOURCE_REVISION,
                    "review": "transcript_and_endpoint_label",
                }
            )
    with (target / "adaptive-exclusions.jsonl").open("w") as exclusions:
        for identity in identities:
            exclusions.write(json.dumps(identity) + "\n")
    return {identity["group"] for identity in identities}


def calibration_rows(paths_by_language, excluded_groups, count_per_language):
    selected = []
    columns = ["id", "silence_spans", "words", "language"]
    for language, paths in paths_by_language:
        candidates = {}
        for path in paths:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
                for row in batch.to_pylist():
                    spans = row["silence_spans"]
                    group = source_group(row["id"])
                    if group in excluded_groups or group in candidates or not row["words"] or not spans:
                        continue
                    if spans[-1]["label"] == "eot" and 0 < spans[-1]["start"] <= 12:
                        candidates[group] = row
        ranked = sorted(
            candidates.values(),
            key=lambda row: hashlib.sha256(f"calibration:{row['id']}".encode()).digest(),
        )
        required = count_per_language * 2
        if len(ranked) < required:
            raise ValueError(f"{language}: insufficient disjoint calibration groups")
        selected.extend(
            ("fit" if index < count_per_language else "validation", language, row)
            for index, row in enumerate(ranked[:required])
        )
    return selected


def save_calibration(target, paths_by_language, excluded_groups, count_per_language):
    directory = target / "calibration"
    directory.mkdir(exist_ok=True)
    selected = calibration_rows(paths_by_language, excluded_groups, count_per_language)
    audio_rows = {}
    for language, paths in paths_by_language:
        wanted = {row["id"] for _, selected_language, row in selected if selected_language == language}
        audio_rows.update(rows_by_id(paths, wanted))
    manifests = {split: (directory / f"calibration-{split}.jsonl").open("w") for split in ("fit", "validation")}
    try:
        for split, language, metadata in selected:
            recording = metadata["id"]
            row = audio_rows[recording]
            pcm = natural_pcm(row)
            last_word = last_word_sample(row, pcm)
            holds = sorted(
                (span for span in row["silence_spans"] if span["label"] == "hold"),
                key=lambda span: (span["end"], span["start"]),
            )
            resumptions = {}
            labeled_holds = []
            for hold in holds:
                resume = round(hold["end"] * RATE) + LEADING_SAMPLES
                resumptions.setdefault(resume, hold_duration_ms(hold))
                labeled_holds.append(
                    {
                        "start_sample": round(hold["start"] * RATE) + LEADING_SAMPLES,
                        "resume_sample": resume,
                        "pause_ms": hold_duration_ms(hold),
                    }
                )
            resume_samples = sorted(resumptions)
            scenario = f"calibration-{split}-{language}-{recording}"
            audio_length = write_wave(directory, scenario, pcm, last_word)
            manifests[split].write(
                json.dumps(
                    {
                        "id": scenario,
                        "group": source_group(recording),
                        "language": language,
                        "recording": recording,
                        "split": split,
                        "cohort": f"{language}_calibration",
                        "expected": reference_words(row),
                        "last_word": audio_length,
                        "resume_samples": resume_samples,
                        "resume_pause_ms": [resumptions[resume] for resume in resume_samples],
                        "labeled_holds": labeled_holds,
                        "dataset": SOURCE_DATASET,
                        "revision": SOURCE_REVISION,
                    }
                )
                + "\n"
            )
    finally:
        for manifest in manifests.values():
            manifest.close()


def save(target, manifest, scenario_id, cohort, pcm, last_word, expected, hold=None):
    if not 0 < last_word <= min(len(pcm), MAX_TRIAL_SAMPLES) or not expected.strip():
        raise ValueError(f"invalid trial: {scenario_id}")
    audio_length = write_wave(target, scenario_id, pcm, last_word)
    row = {"id": scenario_id, "cohort": cohort, "last_word": audio_length, "expected": expected}
    if hold:
        if not 0 < hold["resume_sample"] < last_word:
            raise ValueError(f"pause is not mid-turn: {scenario_id}")
        row["pause_ms"] = hold["pause_ms"]
        row["resume_sample"] = hold["resume_sample"] + LEADING_SAMPLES
    manifest.write(json.dumps(row) + "\n")


def write_wave(target, scenario_id, pcm, last_word):
    if not 0 < last_word <= min(len(pcm), MAX_TRIAL_SAMPLES):
        raise ValueError(f"invalid trial: {scenario_id}")
    speech = pcm[:last_word]
    if max(int(speech.max()), -int(speech.min())) < MIN_SPEECH_PEAK_PCM:
        raise ValueError(f"missing speech: {scenario_id}")
    audio = np.concatenate((np.zeros(LEADING_SAMPLES, dtype="<i2"), speech))
    with wave.open(str(target / f"{scenario_id}.wav"), "wb") as writer:
        writer.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        writer.writeframes(audio.astype("<i2", copy=False).tobytes())
    return len(audio)


def latency_rows(paths_by_language, excluded, normal_per_split):
    ranked = {"normal": {}, "hold": {}}
    for language, paths in paths_by_language:
        for path in paths:
            for batch in pq.ParquetFile(path).iter_batches(
                batch_size=64, columns=["id", "words", "silence_spans", "cohort"]
            ):
                for row in batch.to_pylist():
                    group = source_group(row["id"])
                    if group in excluded or not row["words"] or not row["silence_spans"]:
                        continue
                    spans = row["silence_spans"]
                    if spans[-1]["label"] != "eot":
                        continue
                    holds = [span for span in spans if span["label"] == "hold"]
                    target = latency_hold(row["words"], holds)
                    if target is not None:
                        ranked["hold"].setdefault(group, []).append((language, row, target))
                    elif not holds and 0 < spans[-1]["start"] <= MAX_TRIAL_SAMPLES / RATE:
                        ranked["normal"].setdefault(group, []).append((language, row, None))
    splits = ("blind", "validation", "fit")
    selected = {split: [] for split in splits}
    used = set(excluded)
    for kind in ("hold", "normal"):
        groups = ranked[kind]
        ordered = sorted(groups, key=latency_order)
        if kind == "hold":
            ordered.sort(key=lambda group: groups[group][0][0] != "en")
        else:
            ordered = [group for group in ordered if group not in used]
            ordered = ordered[: normal_per_split * len(splits)]
            if len(ordered) != normal_per_split * len(splits):
                raise ValueError("insufficient independent ordinary turns")
        for index, group in enumerate(ordered):
            entry = min(groups[group], key=lambda item: latency_order(item[1]["id"]))
            selected[splits[index % len(splits)]].append(entry)
            used.add(group)
    if any(not any(hold for _, _, hold in entries) for entries in selected.values()):
        raise ValueError("independent fit, calibration and blind sets each require a natural long pause")
    return selected


def latency_order(identity):
    return hashlib.sha256(f"latency-turn:{identity}".encode()).digest()


def latency_hold(words, holds):
    for hold in sorted(holds, key=lambda span: abs(hold_duration_ms(span) - 2500)):
        if not 2000 <= hold_duration_ms(hold) <= 3000:
            continue
        before = [word for word in words if word["end"] <= hold["start"] + 0.15]
        after = [word for word in words if word["start"] >= hold["end"] - 0.15]
        if not before or not after or before[-1] is after[0]:
            continue
        opening = before[-4:]
        continuation = after[:4]
        start = max(0, opening[0]["start"] - 0.12)
        end = continuation[-1]["end"] + 0.12
        if 0 < end - start <= MAX_TRIAL_SAMPLES / RATE:
            return hold, start, end, opening + continuation
    return None


def save_latency(target, paths_by_language, exclusions, normal_per_split):
    excluded = read_excluded_groups(exclusions)
    if not excluded or normal_per_split <= 0:
        raise ValueError("latency fixtures require prior recording exclusions and ordinary turns")
    subsets = latency_rows(paths_by_language, excluded, normal_per_split)
    for split, cases in subsets.items():
        audio = {}
        for language, paths in paths_by_language:
            recordings = {row["id"] for lang, row, _ in cases if lang == language}
            if recordings:
                audio.update(rows_by_id(paths, recordings))
        with (target / f"latency-{split}.jsonl").open("w") as manifest:
            for language, row, hold in cases:
                write_latency_trial(target, manifest, split, language, audio[row["id"]], hold)


def write_latency_trial(target, manifest, split, language, row, excerpt):
    recording = row["id"]
    pcm = natural_pcm(row)
    clip = pcm[: last_word_sample(row, pcm)]
    expected = reference_words(row)
    pause = {}
    if excerpt is not None:
        hold, start, end, spoken_words = excerpt
        begin = round(start * RATE)
        clip = clip[begin : round(end * RATE)]
        expected = reference_words({"words": spoken_words})
        pause = {
            "pause_ms": hold_duration_ms(hold),
            "resume_sample": round(hold["end"] * RATE) - begin + LEADING_SAMPLES,
        }
    kind = "hold" if excerpt is not None else "normal"
    trial_id = f"latency-{split}-{kind}-{recording}"
    length = write_wave(target, trial_id, clip, len(clip))
    if pause and not 0 < pause["resume_sample"] < length:
        raise ValueError(f"{trial_id}: excerpt has no continuation")
    manifest.write(
        json.dumps(
            {
                "id": trial_id,
                "group": source_group(recording),
                "recording": recording,
                "language": language,
                "cohort": f"{language}_latency_{kind}",
                "expected": expected,
                "last_word": length,
                "dataset": SOURCE_DATASET,
                "revision": SOURCE_REVISION,
                **pause,
            }
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("parquet", nargs=2, type=Path)
    parser.add_argument("--language", nargs=2, action="append", default=[])
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--calibration-per-language", type=int, default=0)
    parser.add_argument("--calibration-only", action="store_true")
    parser.add_argument("--latency-exclude", action="append", type=Path, default=[])
    args = parser.parse_args()
    if args.calibration_per_language < 0:
        parser.error("--calibration-per-language must be nonnegative")
    if args.calibration_only and not args.calibration_per_language:
        parser.error("--calibration-only requires --calibration-per-language")
    args.target.mkdir(parents=True, exist_ok=True)
    paths_by_language = [
        ("en", args.parquet),
        *((language, [Path(path)]) for language, path in args.language),
    ]
    if args.latency_exclude:
        if not all(path.is_file() for path in args.latency_exclude):
            parser.error("all latency exclusion manifests must exist")
        save_latency(
            args.target,
            paths_by_language,
            args.latency_exclude,
            json.loads(FIXTURE_PLAN.read_text())["adaptive"]["latency_normal_per_split"],
        )
        return
    if args.calibration_only:
        excluded_groups = read_excluded_groups(
            [
                args.target / "locked-exclusions.jsonl",
                args.target / "adaptive-exclusions.jsonl",
            ]
        )
        if not excluded_groups:
            parser.error("stage locked or fresh exclusions before calibration-only selection")
        save_calibration(
            args.target,
            paths_by_language,
            excluded_groups,
            args.calibration_per_language,
        )
        return
    locked = set()
    with (args.target / "manifest.jsonl").open("w") as manifest:
        for trial in load_trials(args.original, PAUSES_MS):
            hold = {"pause_ms": trial.pause_ms, "resume_sample": trial.resume_sample} if trial.pause_ms else None
            save(
                args.target,
                manifest,
                f"original-{trial.clip}-{trial.pause_ms}",
                "original",
                trial.speech,
                len(trial.speech),
                trial.expected,
                hold,
            )
        for row, pause in natural_rows(args.parquet):
            locked.add(row["id"])
            pcm = natural_pcm(row)
            last_word = min(len(pcm), round(row["silence_spans"][-1]["start"] * RATE))
            hold = (
                {"pause_ms": round(1000 * (pause["end"] - pause["start"])), "resume_sample": round(pause["end"] * RATE)}
                if pause
                else None
            )
            save(
                args.target,
                manifest,
                f"eot-{row['id']}",
                "natural_hold" if pause else "short_reply",
                pcm,
                last_word,
                reference_words(row),
                hold,
            )
    if args.language:
        with (args.target / "multilingual.jsonl").open("w") as manifest:
            for language, path in args.language:
                locked.update(save_multilingual(args.target, manifest, language, Path(path)))
    if args.holdout:
        with (args.target / "endpoint-holdout.jsonl").open("w") as manifest:
            for language, paths in [("en", args.parquet), *((lang, [Path(path)]) for lang, path in args.language)]:
                locked.update(save_holdout(args.target, manifest, language, paths, locked))
    write_group_exclusions(args.target / "locked-exclusions.jsonl", locked)
    excluded_groups = {source_group(recording) for recording in locked}
    if args.fresh:
        excluded_groups.update(save_fresh(args.target, paths_by_language, excluded_groups))
    if args.calibration_per_language:
        save_calibration(
            args.target,
            paths_by_language,
            excluded_groups,
            args.calibration_per_language,
        )


if __name__ == "__main__":
    main()
