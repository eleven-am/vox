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


def reference_words(row):
    return " ".join(word["word"].strip() for word in row["words"])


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
    prefix = prefix[:last_word_sample(opening, prefix)]
    suffix = natural_pcm(continuation)
    suffix = suffix[:last_word_sample(continuation, suffix)]
    prefix_text = reference_words(opening)
    complete_id = f"eot-multilingual-{opening['id']}"
    save(target, manifest, complete_id, f"{language}_complete", prefix, len(prefix), prefix_text)
    pause_ms = 3000
    pause = np.zeros(pause_ms * RATE // 1000, dtype="<i2")
    paired = np.concatenate((prefix, pause, suffix))
    save(
        target, manifest, f"{complete_id}-continue", f"{language}_paired", paired, len(paired),
        f"{prefix_text} {reference_words(continuation)}",
        {"pause_ms": pause_ms, "resume_sample": len(prefix) + len(pause)},
    )
    pcm = natural_pcm(paused)
    save(
        target, manifest, f"eot-multilingual-{paused['id']}", f"{language}_natural_hold", pcm,
        last_word_sample(paused, pcm), reference_words(paused),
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
                eligible = [span for span in holds if 1000 <= hold_duration_ms(span) <= 4150]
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
            groups = {
                low: [(row, span) for row, span in rows if low <= hold_duration_ms(span) <= high]
                for low, high in ((1000, 1499), (1500, 2499), (2500, 4150))
            }
            if any(len(group) < 3 for group in groups.values()):
                raise ValueError(f"{language}: insufficient held-out pauses in a duration group")
            selected = [item for group in groups.values() for item in group[:3]]
        else:
            selected = rows[:9]
        if len(selected) != 9:
            raise ValueError(f"{language}: insufficient held-out {cohort} turns")
        for row, pause in selected:
            selected_by_id[row["id"]] = cohort, row, pause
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
                    target, manifest, f"holdout-{language}-{row['id']}", f"{language}_{cohort}",
                    pcm, last_word_sample(row, pcm), reference_words(row), hold,
                )
            if not selected_by_id:
                return
    raise ValueError(f"{language}: missing held-out audio: {sorted(selected_by_id)}")


def save(target, manifest, scenario_id, cohort, pcm, last_word, expected, hold=None):
    if not 0 < last_word <= min(len(pcm), MAX_TRIAL_SAMPLES) or not expected.strip():
        raise ValueError(f"invalid trial: {scenario_id}")
    speech = pcm[:last_word]
    if max(int(speech.max()), -int(speech.min())) < MIN_SPEECH_PEAK_PCM:
        raise ValueError(f"missing speech: {scenario_id}")
    audio = np.concatenate((np.zeros(LEADING_SAMPLES, dtype="<i2"), speech))
    with wave.open(str(target / f"{scenario_id}.wav"), "wb") as writer:
        writer.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        writer.writeframes(audio.astype("<i2", copy=False).tobytes())
    row = {"id": scenario_id, "cohort": cohort, "last_word": len(audio), "expected": expected}
    if hold:
        if not 0 < hold["resume_sample"] < last_word:
            raise ValueError(f"pause is not mid-turn: {scenario_id}")
        row["pause_ms"] = hold["pause_ms"]
        row["resume_sample"] = hold["resume_sample"] + LEADING_SAMPLES
    manifest.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("parquet", nargs=2, type=Path)
    parser.add_argument("--language", nargs=2, action="append", default=[])
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    args.target.mkdir(parents=True, exist_ok=True)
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
                save_holdout(args.target, manifest, language, paths, locked)


if __name__ == "__main__":
    main()
