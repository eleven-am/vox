import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import re
import statistics
import subprocess
import sys
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from replay_fixtures import FRAME, LEADING_SAMPLES, RATE, load_trials
from vox_parakeet.nemo_adapter import DEFAULT_MODEL_ID, ParakeetNemoAdapter

from vox.conversation.profiles import resolve_turn_policy
from vox.conversation.transcripts import EndpointCommitDelayPolicy
from vox.core.ner import preload_model
from vox.operations.conversation import (
    ConvErrorEvent,
    ConversationOrchestrator,
    ConversationSessionConfig,
    ConvSpeechStoppedEvent,
    ConvTranscriptDoneEvent,
    ConvTurnEouPredictedEvent,
    serialize_conversation_event,
)
from vox.streaming.eou import DEFAULT_TURN_DETECTOR, SMART_TURN_MODEL, create_turn_detector

MAX_TRAILING_SECONDS = 3.2
MODEL = "parakeet-stt:tdt-0.6b-v3"
SILERO_ONLY = "silero-only"


@dataclass(frozen=True)
class Variant:
    name: str
    silence_ms: int
    quick_commit: bool = False
    turn_detector: str = DEFAULT_TURN_DETECTOR

    @property
    def scores_turns(self) -> bool:
        return self.turn_detector != SILERO_ONLY


@dataclass(frozen=True)
class Received:
    at: float
    payload: dict


class HighConfidenceQuickCommit(EndpointCommitDelayPolicy):
    def commit_delay_ms(self, *, recent_pause_ms=(), eou_probability=None, eou_threshold=None):
        delay = super().commit_delay_ms(
            recent_pause_ms=recent_pause_ms,
            eou_probability=eou_probability,
            eou_threshold=eou_threshold,
        )
        if eou_probability is not None and eou_probability >= max(0.85, eou_threshold or 0):
            return min(delay, 100)
        return delay


class LoadedModels:
    def __init__(self, models):
        self.models = models

    @asynccontextmanager
    async def acquire(self, model: str):
        if model not in self.models:
            raise ValueError(f"unavailable benchmark model: {model}")
        yield self.models[model]


def cgroup_usage(root: Path = Path("/sys/fs/cgroup")):
    cpu = dict(line.split() for line in (root / "cpu.stat").read_text().splitlines())
    return {
        "cpu_seconds": int(cpu["usage_usec"]) / 1_000_000,
        "ram_bytes": int((root / "memory.current").read_text()),
        "peak_ram_bytes": int((root / "memory.peak").read_text()),
    }


def summarize(results):
    correct = [row["final_ms"] for row in results if row["exact"]]
    ended = [row for row in results if row["final_ms"] is not None]
    return {
        "count": len(results),
        "correct": len(correct),
        "premature": sum(row["premature"] for row in results),
        "pause_trials": sum(row["pause_ms"] > 0 for row in results),
        "pause_trials_with_vad_split": sum(row["pause_split"] for row in results),
        "pause_trials_with_eou": sum(row["pre_resume_predictions"] > 0 for row in results),
        "pause_cutoffs": sum(row["premature"] and row["pause_ms"] > 0 for row in results),
        "incorrect_without_cutoff": sum(not row["exact"] and not row["premature"] for row in ended),
        "no_final_after_last_word": len(results) - len(ended),
        "correct_median_ms": statistics.median(correct) if correct else None,
        "correct_p90_ms": float(np.quantile(correct, 0.9)) if correct else None,
    }


def words(text: str):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.casefold().replace("’", "'"))


async def receive_agent_events(orchestrator, finals, stops, predictions):
    async for event in orchestrator.events():
        received = time.monotonic()
        if isinstance(event, ConvTranscriptDoneEvent):
            payload = serialize_conversation_event(event)
            if payload is None:
                raise ValueError("could not serialize completed transcript")
            finals.append(Received(received, payload))
        if isinstance(event, ConvSpeechStoppedEvent):
            stops.append(Received(received, {"timestamp_ms": event.timestamp_ms}))
        if isinstance(event, ConvTurnEouPredictedEvent):
            predictions.append(event)
        if isinstance(event, ConvErrorEvent):
            raise RuntimeError(event.message)


async def send_realtime(orchestrator, samples, origin):
    for index in range(0, len(samples), FRAME):
        frame = samples[index : index + FRAME]
        deadline = origin + (index + len(frame)) / RATE
        await asyncio.sleep(max(0.0, deadline - time.monotonic()))
        await orchestrator.ingest_pcm16(frame.tobytes(), RATE)


def pause_resume_ms(trial):
    if trial.resume_sample is None:
        return None
    return (LEADING_SAMPLES + trial.resume_sample) * 1000 / RATE


def score(finals, trial, last_word):
    committed = [item for item in finals if item.at >= last_word]
    first = committed[0] if committed else None
    resume_ms = pause_resume_ms(trial)
    premature = any(
        item.at < last_word or (resume_ms is not None and item.payload["end_ms"] <= resume_ms) for item in finals
    )
    exact = first is not None and words(first.payload["transcript"]) == words(trial.expected)
    return first, premature, exact and not premature


async def replay(scheduler, trial, variant, *, fixed_trailing_audio=False):
    browser = resolve_turn_policy("browser_default")[1]
    policy = replace(browser, vad_min_silence_ms=variant.silence_ms)
    orchestrator = ConversationOrchestrator(scheduler=scheduler)
    await orchestrator.start_session(
        ConversationSessionConfig(
            stt_model=MODEL,
            tts_model="unused",
            turn_profile="browser_default",
            policy=policy,
            turn_detector=variant.turn_detector,
        )
    )
    if not variant.scores_turns:
        orchestrator._session._pipeline._eou_disabled = True
    if variant.quick_commit:
        orchestrator._session._endpoint_commit_delay = HighConfidenceQuickCommit.from_turn_policy(policy)
    finals, stops, predictions = [], [], []
    receiver = asyncio.create_task(receive_agent_events(orchestrator, finals, stops, predictions))
    samples = np.concatenate((np.zeros(LEADING_SAMPLES, dtype="<i2"), trial.speech))
    origin = time.monotonic()
    last_word = origin + len(samples) / RATE
    try:
        await send_realtime(orchestrator, samples, origin)
        for step in range(round(MAX_TRAILING_SECONDS / (FRAME / RATE))):
            if not fixed_trailing_audio and any(final.at >= last_word for final in finals):
                break
            deadline = last_word + (step + 1) * FRAME / RATE
            await asyncio.sleep(max(0.0, deadline - time.monotonic()))
            await orchestrator.ingest_pcm16(bytes(FRAME * 2), RATE)
        await asyncio.sleep(0)
        if receiver.done():
            receiver.result()
    finally:
        await orchestrator.close()
        receiver.cancel()
        with suppress(asyncio.CancelledError):
            await receiver

    first, premature, exact = score(finals, trial, last_word)
    if any(
        not variant.scores_turns
        or prediction.turn_detector != variant.turn_detector
        or not math.isfinite(prediction.probability)
        for prediction in predictions
    ):
        raise RuntimeError(f"unexpected EOU prediction for {variant.turn_detector} on {trial.clip}")
    resume_ms = pause_resume_ms(trial)
    last_stop = next((stop.at for stop in reversed(stops) if stop.at >= last_word), None)
    return {
        "variant": variant.name,
        "clip": trial.clip,
        "pause_ms": trial.pause_ms,
        "premature": premature,
        "exact": exact,
        "final_ms": round((first.at - last_word) * 1000, 1) if first else None,
        "vad_ms": round((last_stop - last_word) * 1000, 1) if last_stop else None,
        "eou": first.payload.get("eou_probability") if first else None,
        "segments": len(stops),
        "pause_split": any(resume_ms is not None and stop.payload["timestamp_ms"] <= resume_ms for stop in stops),
        "eou_predictions": len(predictions),
        "pre_resume_predictions": sum(
            resume_ms is not None and prediction.end_ms <= resume_ms for prediction in predictions
        ),
        "final_transcript": first.payload["transcript"] if first else None,
    }


async def run_timing(directory: Path):
    adapter = ParakeetNemoAdapter()
    try:
        await asyncio.to_thread(adapter.load, DEFAULT_MODEL_ID, "cuda")
        await create_turn_detector(DEFAULT_TURN_DETECTOR).preload()
        scheduler = LoadedModels({MODEL: adapter})
        trials = load_trials(directory)
        variants = (
            Variant("browser", 800),
            Variant("vad_600", 600),
            Variant("quick_handoff", 800, True),
            Variant("both", 600, True),
        )
        await replay(scheduler, trials[0], variants[0])
        for variant in variants:
            results = []
            for trial in trials:
                row = await replay(scheduler, trial, variant)
                results.append(row)
                print("final_case=" + json.dumps(row), flush=True)
            correct = [row["final_ms"] for row in results if row["exact"]]
            ended = [row["final_ms"] for row in results if row["final_ms"] is not None]
            early = [row for row in results if row["premature"]]
            print(
                "final_summary="
                + json.dumps(
                    {
                        "variant": variant.name,
                        "count": len(results),
                        "correct": len(correct),
                        "premature": len(early),
                        "no_final": len(results) - len(ended),
                        "correct_median_ms": statistics.median(correct) if correct else None,
                        "correct_p90_ms": float(np.quantile(correct, 0.9)) if correct else None,
                        "all_median_ms": statistics.median(ended) if ended else None,
                    }
                ),
                flush=True,
            )
    finally:
        await asyncio.to_thread(adapter.unload)
        adapter.close_execution_lane()


async def compare(directory, detector, smart_turn_directory, checkpoint):
    if detector == SMART_TURN_MODEL:
        from vox_smart_turn.adapter import SmartTurnV3Adapter

        smart = SmartTurnV3Adapter()
    else:
        smart = None
    adapter = ParakeetNemoAdapter()
    initial = cgroup_usage()
    browser = resolve_turn_policy("browser_default")[1]
    variant = Variant(detector, browser.vad_min_silence_ms, turn_detector=detector)
    try:
        if not await asyncio.to_thread(preload_model, "en"):
            raise RuntimeError("could not warm English transcript annotation for this replay")
        await asyncio.to_thread(adapter.load, str(checkpoint or DEFAULT_MODEL_ID), "cuda")
        models = {MODEL: adapter}
        if smart is not None:
            if not (smart_turn_directory / "smart-turn-v3.2-cpu.onnx").is_file():
                raise FileNotFoundError("benchmark requires smart-turn-v3.2-cpu.onnx")
            await asyncio.to_thread(smart.load, str(smart_turn_directory), "cpu", provider="cpu")
            models[SMART_TURN_MODEL] = smart
        scheduler = LoadedModels(models)
        if variant.scores_turns:
            await create_turn_detector(detector, scheduler=scheduler).preload()
        trials = load_trials(directory)
        warmup = await replay(scheduler, trials[0], variant)
        if warmup["final_ms"] is None:
            raise RuntimeError(f"no final transcript during {detector} warm-up")
        if variant.scores_turns and warmup["eou_predictions"] == 0:
            raise RuntimeError(f"no valid {detector} prediction during warm-up")
        warmed = cgroup_usage()
        started = time.monotonic()
        results = []
        for trial in trials:
            row = await replay(scheduler, trial, variant, fixed_trailing_audio=True)
            if variant.scores_turns and row["final_ms"] is not None and row["eou_predictions"] == 0:
                raise RuntimeError(f"benchmark observed a final with no {detector} prediction on {trial.clip}")
            results.append(row)
            print("final_case=" + json.dumps(row), flush=True)
        finished = cgroup_usage()
        wall = time.monotonic() - started
        cpu = finished["cpu_seconds"] - warmed["cpu_seconds"]
        fingerprint = hashlib.sha256()
        for trial in trials:
            fingerprint.update(trial.clip.encode())
            fingerprint.update(trial.expected.encode())
            fingerprint.update(trial.speech.tobytes())
        print(
            "eou_summary="
            + json.dumps(
                {
                    "variant": detector,
                    "fixture_fingerprint": fingerprint.hexdigest(),
                    **summarize(results),
                    "scored_cpu_seconds": round(cpu, 3),
                    "scored_wall_seconds": round(wall, 3),
                    "scored_mean_cores": round(cpu / wall, 3),
                    "warm_ram_bytes": warmed["ram_bytes"],
                    "peak_ram_bytes": finished["peak_ram_bytes"],
                    "cpu_seconds_with_startup": round(finished["cpu_seconds"] - initial["cpu_seconds"], 3),
                }
            ),
            flush=True,
        )
    finally:
        await asyncio.to_thread(adapter.unload)
        adapter.close_execution_lane()
        if smart is not None:
            await asyncio.to_thread(smart.unload)
            smart.close_execution_lane()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--detector", choices=(SILERO_ONLY, DEFAULT_TURN_DETECTOR, SMART_TURN_MODEL))
    parser.add_argument("--smart-turn-directory", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    fixtures = args.fixtures
    if args.detector is not None:
        if args.detector == SMART_TURN_MODEL and args.smart_turn_directory is None:
            parser.error("--smart-turn-directory is required for Smart Turn")
        asyncio.run(compare(fixtures, args.detector, args.smart_turn_directory, args.checkpoint))
        sys.exit(0)
    asyncio.run(run_timing(fixtures))
    runtime = Path(os.environ["VOX_HOME"]) / "runtime" / "parakeet-nemo"
    python_paths = [str(runtime), *(path for path in os.environ.get("PYTHONPATH", "").split(os.pathsep) if path)]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(python_paths))
    subprocess.run(
        [sys.executable, "-B", str(Path(__file__).with_name("phrase_boosting.py")), str(fixtures)],
        env=env,
        check=True,
    )
