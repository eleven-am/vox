import argparse
import asyncio
import hashlib
import json
import math
import re
import wave
from dataclasses import dataclass, field
from pathlib import Path

import grpc
import numpy as np

from vox.grpc import vox_pb2 as wire
from vox.grpc.vox_pb2_grpc import ConversationServiceStub

RATE = 16000
FRAME = RATE // 50
GROUPS = ("manifest.jsonl", "multilingual.jsonl", "endpoint-holdout.jsonl")
REPLY = "I heard you. Thanks for telling me."
GENERATION = "replay-reply"
END_COVERAGE_MS = 300
LISTEN_TAIL = 7
REPLY_TIMEOUT = 12
SERVER_START_TIMEOUT = 1200
ENDPOINT_CONTROLS = {
    "original-7127-75947-0034-0": ("complete", "commit"),
    "eot-en__1115_49__user_turn_008": ("incomplete", "wait"),
}


@dataclass(frozen=True)
class Trial:
    id: str
    expected: str
    cohort: str
    last_word: int
    resume_sample: int | None = None
    pause_ms: int = 0

    @property
    def language(self):
        prefix = self.cohort.split("_", 1)[0]
        return prefix if prefix in ("es", "fr") else "en"


@dataclass(frozen=True)
class Final:
    received_at: float
    speech_end_ms: int
    text: str


@dataclass(frozen=True)
class PreviewEvidence:
    preview_id: int
    start_ms: int
    end_ms: int
    received_ms: float
    text: str
    preceding_commit: bool


@dataclass
class Result:
    finals: list[Final] = field(default_factory=list)
    previews: dict[int, int] = field(default_factory=dict)
    preview_text: list[PreviewEvidence] | None = None
    revocations: set[int] = field(default_factory=set)
    first_pcm_at: float | None = None
    reply_expected: bool = False
    last_word_write_lag_ms: float = 0.0
    endpoint_verdicts: list[tuple[str, str]] = field(default_factory=list)


def words(text):
    return re.findall(r"[^\W_]+(?:['’][^\W_]+)*", text.casefold().replace("’", "'"))


def load_trials(root):
    trials = [Trial(**json.loads(line)) for manifest in GROUPS for line in (root / manifest).read_text().splitlines()]
    if len(trials) != 118 or len({trial.id for trial in trials}) != 118:
        raise ValueError("expected 118 unique replay fixtures")
    return trials


def load_adaptive_trials(root):
    trials = [Trial(**json.loads(line)) for line in (root / "adaptive.jsonl").read_text().splitlines()]
    identities = {
        row["id"]: row for row in map(json.loads, (root / "adaptive-exclusions.jsonl").read_text().splitlines())
    }
    roles = {identity["role"] for identity in identities.values()}
    if not trials or len(trials) != len(identities) or {trial.id for trial in trials} != identities.keys():
        raise ValueError("adaptive fixtures and source identities differ")
    if roles != {"ack", "sentence"}:
        raise ValueError("adaptive fixtures require acknowledgement and sentence roles")
    if {identity["language"] for identity in identities.values() if identity["role"] == "sentence"} != {
        "en",
        "es",
        "fr",
    }:
        raise ValueError("adaptive sentence fixtures require English, Spanish, and French")
    coverage = {(identity["language"], identity["label"]) for identity in identities.values()}
    if coverage != {(language, label) for language in ("en", "es", "fr") for label in ("clean", "hold")}:
        raise ValueError("adaptive fixtures require clean and natural-hold cases per language")
    if len({identity["group"] for identity in identities.values()}) != len(identities):
        raise ValueError("adaptive fixtures must use disjoint source groups")
    return trials, identities


def read_pcm(root, trial):
    with wave.open(str(root / f"{trial.id}.wav"), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) != (
            RATE,
            1,
            2,
            trial.last_word,
        ):
            raise ValueError(f"{trial.id}: invalid PCM or fixture clock")
        return wav.readframes(trial.last_word)


def fixture_digest(root, trials):
    digest = hashlib.sha256()
    for trial in trials:
        digest.update((json.dumps(vars(trial), sort_keys=True) + "\n").encode())
        digest.update(read_pcm(root, trial))
    return digest.hexdigest()


def non_silent(packet):
    if not packet.audio or len(packet.audio) % 2 or not packet.sample_rate:
        raise ValueError("invalid PCM reply packet")
    samples = np.frombuffer(packet.audio, dtype="<i2")
    return bool(((samples >= 32) | (samples <= -32)).any())


def continuation_prefix(trial, final):
    observed = words(final.text)
    expected = words(trial.expected)
    return (
        trial.resume_sample is not None and 0 < len(observed) < len(expected) and observed == expected[: len(observed)]
    )


def rust_boundary_cutoff(trial, final):
    return (
        trial.resume_sample is not None
        and final.speech_end_ms <= trial.resume_sample * 1000 / RATE
        or final.speech_end_ms + END_COVERAGE_MS < trial.last_word * 1000 / RATE
    )


def trial_report(trial, last_word, result, arm):
    finals = result.finals
    cutoff = any(final.received_at < last_word for final in finals)
    suspected_cutoff = not cutoff and any(continuation_prefix(trial, final) for final in finals)
    boundary_cutoff = any(rust_boundary_cutoff(trial, final) for final in finals) if arm == "rust" else None
    exact = len(finals) == 1 and not cutoff and words(finals[0].text) == words(trial.expected)
    return {
        "id": trial.id,
        "language": trial.language,
        "cohort": trial.cohort,
        "pause_ms": trial.pause_ms,
        "cutoff": cutoff,
        "exact": exact,
        "suspected_cutoff": suspected_cutoff,
        "rust_boundary_cutoff": boundary_cutoff,
        "last_word_write_lag_ms": result.last_word_write_lag_ms,
        "missing_final": not finals,
        "duplicate_final": len(finals) > 1,
        "wrong_final": len(finals) == 1 and not cutoff and not exact,
        "finals": [
            {
                "received_ms": round((final.received_at - last_word) * 1000, 1),
                "end_ms": final.speech_end_ms,
                "text": final.text,
            }
            for final in finals
        ],
        "correct_final_ms": round((finals[0].received_at - last_word) * 1000, 1) if exact else None,
        "first_reply_pcm_ms": round((result.first_pcm_at - last_word) * 1000, 1)
        if result.first_pcm_at is not None
        else None,
        "missing_reply_audio": result.reply_expected and result.first_pcm_at is None,
        "endpoint_verdicts": result.endpoint_verdicts,
        "previews": len(result.previews),
        "preview_revocations": len(result.revocations),
        "continuation_previews": sum(
            trial.resume_sample is not None and end_ms <= trial.resume_sample * 1000 / RATE
            for end_ms in result.previews.values()
        ),
        "unrevoked_continuation_previews": sum(
            trial.resume_sample is not None
            and end_ms <= trial.resume_sample * 1000 / RATE
            and preview_id not in result.revocations
            for preview_id, end_ms in result.previews.items()
        ),
    }


async def send_reply(call, generation=GENERATION, output=None, text=REPLY):
    await call.write(
        wire.ConverseClientMessage(
            response_start=wire.ConversationResponseStart(generation_id=generation, output=output),
        )
    )
    await call.write(
        wire.ConverseClientMessage(
            response_delta=wire.ConversationResponseDelta(generation_id=generation, delta=text),
        )
    )
    await call.write(
        wire.ConverseClientMessage(
            response_commit=wire.ConversationResponseCommit(generation_id=generation),
        )
    )


async def receive(call, trial, last_word, request_reply, result, arm):
    response_id = None
    committed = False
    clock = asyncio.get_running_loop()
    while (event := await call.read()) is not grpc.aio.EOF:
        received = clock.time()
        kind = event.WhichOneof("msg")
        if kind == "turn_preview":
            preview = event.turn_preview
            result.previews[preview.preview_id] = preview.end_ms
            if result.preview_text is not None:
                result.preview_text.append(
                    PreviewEvidence(
                        preview.preview_id,
                        preview.start_ms,
                        preview.end_ms,
                        round(1000 * (received - last_word), 1),
                        preview.transcript,
                        committed,
                    )
                )
        elif kind == "turn_preview_revoked":
            preview_id = event.turn_preview_revoked.preview_id
            if preview_id not in result.previews or preview_id in result.revocations:
                raise RuntimeError(f"{trial.id}: invalid preview revocation")
            result.revocations.add(preview_id)
        elif kind == "turn_eou_predicted":
            prediction = event.turn_eou_predicted
            result.endpoint_verdicts.append((prediction.decision, prediction.action))
            committed |= prediction.action == "commit"
        elif kind == "transcript_done":
            committed = True
            item = event.transcript_done
            if item.preview_id in result.revocations:
                raise RuntimeError(f"{trial.id}: a final referenced a revoked preview")
            final = Final(received, item.end_ms, item.transcript)
            result.finals.append(final)
            before_end = rust_boundary_cutoff(trial, final) if arm == "rust" else continuation_prefix(trial, final)
            eligible = not before_end
            if received >= last_word and eligible and not result.reply_expected:
                result.reply_expected = True
                request_reply.set()
        elif kind == "response_created" and event.response_created.generation_id == GENERATION:
            response_id = event.response_created.response_id
        elif kind == "audio_delta" and event.audio_delta.response_id == response_id:
            if result.first_pcm_at is None and non_silent(event.audio_delta):
                result.first_pcm_at = received
        elif kind == "error":
            raise RuntimeError(f"{trial.id}: Vox returned {event.error.code}: {event.error.message}")


async def write_replay(call, pcm, origin, request_reply, result, tail):
    clock = asyncio.get_running_loop()
    samples = memoryview(pcm)
    packet_bytes = FRAME * 2
    total = len(pcm) + tail * RATE * 2
    reply_sent = False
    start = 0
    while start < total:
        edge = len(pcm) if start < len(pcm) else total
        stop = min(start + packet_bytes, edge)
        await asyncio.sleep(max(0, origin + stop / (RATE * 2) - clock.time()))
        payload = bytes(samples[start:stop]).ljust(stop - start, b"\0")
        await call.write(
            wire.ConverseClientMessage(
                audio_append=wire.ConversationAudioAppend(pcm16=payload, sample_rate=RATE),
            )
        )
        if stop == len(pcm):
            result.last_word_write_lag_ms = round(max(0, clock.time() - origin - stop / (RATE * 2)) * 1000, 1)
        if request_reply.is_set() and not reply_sent:
            await send_reply(call)
            reply_sent = True
        start = stop
    if request_reply.is_set() and not reply_sent:
        await send_reply(call)
        reply_sent = True
    until = clock.time() + (REPLY_TIMEOUT if reply_sent else 0.1)
    while result.first_pcm_at is None and clock.time() < until:
        if not reply_sent and request_reply.is_set():
            await send_reply(call)
            reply_sent = True
            until = clock.time() + REPLY_TIMEOUT
        await asyncio.sleep(0.02)


async def replay(stub, arm, root, trial, *, tail=LISTEN_TAIL, collect_text=False):
    pcm = read_pcm(root, trial)
    result = Result(preview_text=[] if collect_text else None)
    request_reply = asyncio.Event()
    call = stub.Converse(timeout=10 + trial.last_word / RATE + tail + REPLY_TIMEOUT)
    try:
        await call.write(
            wire.ConverseClientMessage(
                session_update=wire.ConversationSessionUpdate(
                    stt_model="parakeet-stt:tdt-0.6b-v3",
                    tts_model="kokoro-tts:v1.0",
                    voice="af_heart",
                    sample_rate=RATE,
                    turn_profile="browser_default" if arm == "python" else "default",
                    turn_previews=arm == "rust",
                )
            )
        )
        first = await asyncio.wait_for(call.read(), timeout=8)
        if not isinstance(first, wire.ConverseServerMessage) or first.WhichOneof("msg") != "session_created":
            raise RuntimeError("isolated Vox did not acknowledge the session")
        if first.session_created.turn_previews != (arm == "rust"):
            raise RuntimeError("Vox did not negotiate the requested preview setting")
        origin = asyncio.get_running_loop().time()
        last_word = origin + trial.last_word / RATE
        reader = asyncio.create_task(receive(call, trial, last_word, request_reply, result, arm))
        writer = asyncio.create_task(write_replay(call, pcm, origin, request_reply, result, tail))
        try:
            finished, _ = await asyncio.wait((reader, writer), return_when=asyncio.FIRST_COMPLETED)
            if reader in finished:
                await reader
                raise RuntimeError("Vox closed the session before the replay ended")
            await writer
        finally:
            call.cancel()
            reader.cancel()
            writer.cancel()
            await asyncio.gather(reader, writer, return_exceptions=True)
        report = trial_report(trial, last_word, result, arm)
        if result.preview_text is not None:
            report["preview_text"] = [
                {**vars(preview), "revoked": preview.preview_id in result.revocations}
                for preview in result.preview_text
            ]
        return report
    finally:
        call.cancel()


def percentile(values, fraction):
    return sorted(values)[math.ceil(len(values) * fraction) - 1] if values else None


def compare(python, rust):
    if any(len(report) != 120 or report[-1] != {"completed": 118} for report in (python, rust)):
        raise ValueError("one or both replays did not complete successfully")
    if python[0]["fixtures"] != rust[0]["fixtures"]:
        raise ValueError("fixture hashes differ")
    if (python[0]["arm"], rust[0]["arm"]) != ("python", "rust"):
        raise ValueError("benchmark reports are not ordered Python then Rust")
    left = {row["id"]: row for row in python[1:-1]}
    right = {row["id"]: row for row in rust[1:-1]}
    if len(left) != 118 or left.keys() != right.keys():
        raise ValueError("incomplete or mismatched replay reports")
    for language in ("en", "fr", "es"):
        ids = [case for case in left if left[case]["language"] == language]
        matched = [case for case in ids if left[case]["exact"] and right[case]["exact"]]
        paired_audio = [
            case for case in matched if all(arm[case]["first_reply_pcm_ms"] is not None for arm in (left, right))
        ]
        for name, arm in (("python", left), ("rust", right)):
            report = {
                "arm": name,
                "language": language,
                "clips": len(ids),
                "paired_correct_finals": len(matched),
                "paired_reply_audio": len(paired_audio),
                "max_last_word_write_lag_ms": max(arm[case]["last_word_write_lag_ms"] for case in ids),
            }
            for key in (
                "exact",
                "cutoff",
                "suspected_cutoff",
                "wrong_final",
                "missing_final",
                "duplicate_final",
                "missing_reply_audio",
                "previews",
                "preview_revocations",
                "continuation_previews",
                "unrevoked_continuation_previews",
            ):
                report[key] = sum(arm[case][key] for case in ids)
            if name == "rust":
                report["rust_boundary_cutoff"] = sum(arm[case]["rust_boundary_cutoff"] for case in ids)
            for key, pairs in (("correct_final_ms", matched), ("first_reply_pcm_ms", paired_audio)):
                for tag, fraction in (("p50", 0.5), ("p90", 0.9)):
                    report[f"{key}_{tag}"] = percentile([arm[case][key] for case in pairs], fraction)
            print(json.dumps(report), flush=True)


async def check_chatterbox_lifecycle(stub):
    chatterbox = "chatterbox-tts-turbo:0.1.7"
    kokoro = "kokoro-tts:v1.0"
    call = stub.Converse(timeout=120)
    clock = asyncio.get_running_loop()
    try:
        await call.write(
            wire.ConverseClientMessage(
                session_update=wire.ConversationSessionUpdate(
                    sample_rate=RATE,
                    turn_previews=True,
                )
            )
        )
        first = await asyncio.wait_for(call.read(), timeout=8)
        if first is grpc.aio.EOF or first.WhichOneof("msg") != "session_created":
            raise RuntimeError("bundled Vox did not acknowledge the model-switch session")
        for generation, model, cancel in (
            ("kokoro-before", None, False),
            ("chatterbox-cancel", chatterbox, True),
            ("chatterbox-after-cancel", chatterbox, False),
            ("kokoro-after", kokoro, False),
        ):
            start = clock.time()
            output = (
                wire.ConversationResponseOutput(
                    model=model,
                    voice="configured" if model == chatterbox else "af_heart",
                )
                if model
                else None
            )
            await send_reply(call, generation, output, REPLY * (12 if cancel else 1))
            response_id = None
            first_pcm = None
            clear = False
            while True:
                event = await call.read()
                if event is grpc.aio.EOF:
                    raise RuntimeError(f"{generation}: isolated Vox closed before the reply completed")
                kind = event.WhichOneof("msg")
                if kind == "error":
                    raise RuntimeError(f"{generation}: {event.error.code}: {event.error.message}")
                if kind == "response_created":
                    created = event.response_created
                    if created.generation_id != generation or created.output.model != (model or kokoro):
                        raise RuntimeError(f"{generation}: incorrect effective model")
                    if model == chatterbox and created.output.voice != "configured":
                        raise RuntimeError(f"{generation}: incorrect effective Chatterbox voice")
                    response_id = created.response_id
                elif kind == "audio_delta":
                    if not response_id or event.audio_delta.response_id != response_id or clear:
                        raise RuntimeError(f"{generation}: stale or unowned reply audio")
                    if first_pcm is None and non_silent(event.audio_delta):
                        first_pcm = round((clock.time() - start) * 1000, 1)
                        if cancel:
                            await call.write(
                                wire.ConverseClientMessage(
                                    response_cancel=wire.ConversationResponseCancel(generation_id=generation),
                                )
                            )
                elif kind == "audio_clear":
                    if not cancel or first_pcm is None or event.audio_clear.response_id != response_id:
                        raise RuntimeError(f"{generation}: unexpected audio clear")
                    clear = True
                elif kind in ("response_done", "response_cancelled"):
                    outcome = getattr(event, kind)
                    expected = "response_cancelled" if cancel else "response_done"
                    if kind != expected or outcome.response_id != response_id or first_pcm is None or cancel != clear:
                        raise RuntimeError(f"{generation}: incorrect synthesis or cancellation lifecycle")
                    print(
                        "VOX_BUNDLE_TTS "
                        + json.dumps(
                            {
                                "case": generation,
                                "model": model or kokoro,
                                "first_pcm_ms": first_pcm,
                                "outcome": kind,
                            }
                        ),
                        flush=True,
                    )
                    break
    finally:
        call.cancel()


async def require_chatterbox_idle_reclaim():
    marker = Path("/assets/chatterbox-released")
    marker.with_name("chatterbox-idle-start").touch()
    clock = asyncio.get_running_loop()
    deadline = clock.time() + 120
    while not marker.is_file():
        if clock.time() >= deadline:
            raise RuntimeError("no release of sampled Chatterbox VRAM after the configured idle interval")
        await asyncio.sleep(1)


def check_endpoint_controls(reports):
    observed = {}
    for trial, verdict in ENDPOINT_CONTROLS.items():
        report = reports[trial]
        if not report["endpoint_verdicts"] or tuple(report["endpoint_verdicts"][-1]) != verdict:
            raise RuntimeError(f"{trial}: expected terminal Smart Turn verdict {verdict}")
        if verdict[1] == "commit":
            latency = report["correct_final_ms"]
            if latency is None or latency >= 2000:
                raise RuntimeError(f"{trial}: known completed turn did not release promptly")
        elif not report["missing_final"]:
            raise RuntimeError(f"{trial}: silence committed a turn declined by Smart Turn")
        observed[trial] = verdict[1]
    return observed


async def wait_for_server():
    starts = Path("/assets/server-ready")
    for _ in range(SERVER_START_TIMEOUT + 5):
        if starts.exists():
            if starts.read_text().strip() != "ready":
                raise RuntimeError("isolated Vox did not start; inspect its container logs")
            return
        await asyncio.sleep(1)
    raise RuntimeError("isolated Vox startup exceeded 20 minutes")


async def run(arm, root, bundled=False, adaptive=False):
    trials = load_trials(root)
    await wait_for_server()
    async with grpc.aio.insecure_channel("127.0.0.1:9090") as channel:
        await asyncio.wait_for(channel.channel_ready(), timeout=20)
        stub = ConversationServiceStub(channel)
        warmup = (
            next(trial for trial in trials if trial.id == next(iter(ENDPOINT_CONTROLS)))
            if bundled or adaptive
            else trials[0]
        )
        for tail in (45, LISTEN_TAIL):
            warm = await replay(stub, arm, root, warmup, tail=tail)
            if not adaptive and warm["first_reply_pcm_ms"] is None:
                raise RuntimeError("warm-up did not produce reply audio")
            if adaptive and not warm["endpoint_verdicts"]:
                raise RuntimeError("warm-up did not exercise the adaptive endpoint")
        print("VOX_COMPARE " + json.dumps({"arm": arm, "fixtures": fixture_digest(root, trials)}), flush=True)
        revoked_continuations = 0
        controls = {}
        errors = []
        for trial in trials:
            try:
                report = await replay(stub, arm, root, trial)
            except Exception as error:
                if not adaptive:
                    raise
                errors.append(trial.id)
                print(
                    "VOX_REPLAY_ERROR " + json.dumps({"id": trial.id, "error": f"{type(error).__name__}: {error}"}),
                    flush=True,
                )
                continue
            if trial.id in ENDPOINT_CONTROLS:
                controls[trial.id] = report
            revoked_continuations += report["continuation_previews"] - report["unrevoked_continuation_previews"]
            print("VOX_COMPARE " + json.dumps(report), flush=True)
        if arm == "rust" and not bundled and not adaptive and not revoked_continuations:
            raise RuntimeError("no Rust preview was revoked on a labeled continuation")
        if bundled:
            print("VOX_BUNDLE_ENDPOINT " + json.dumps(check_endpoint_controls(controls)), flush=True)
            await check_chatterbox_lifecycle(stub)
            await require_chatterbox_idle_reclaim()
        print("VOX_COMPARE " + json.dumps({"completed": len(trials) - len(errors)}), flush=True)
        if adaptive:
            print("VOX_PREVIEW " + json.dumps({"revoked_continuations": revoked_continuations}), flush=True)
            if errors or not revoked_continuations:
                raise RuntimeError(
                    f"replay errors: {len(errors)}; revoked continuation previews: {revoked_continuations}"
                )


def adaptive_semantics(report):
    return report["exact"] and not any(
        report[key]
        for key in (
            "cutoff",
            "suspected_cutoff",
            "rust_boundary_cutoff",
            "missing_final",
            "duplicate_final",
            "unrevoked_continuation_previews",
        )
    )


async def run_adaptive(root):
    trials, identities = load_adaptive_trials(root)
    await wait_for_server()
    failures = []
    async with grpc.aio.insecure_channel("127.0.0.1:9090") as channel:
        await asyncio.wait_for(channel.channel_ready(), timeout=20)
        stub = ConversationServiceStub(channel)
        print(
            "VOX_ADAPTIVE "
            + json.dumps(
                {
                    "fixtures": fixture_digest(root, trials),
                    "sources": [identities[trial.id] for trial in trials],
                }
            ),
            flush=True,
        )
        for trial in trials:
            identity = identities[trial.id]
            try:
                report = await replay(stub, "rust", root, trial)
                passed = adaptive_semantics(report)
                observation = {**report, "source": identity, "passed": passed}
            except Exception as error:
                passed = False
                observation = {
                    "id": trial.id,
                    "source": identity,
                    "passed": False,
                    "error": f"{type(error).__name__}: {error}",
                }
            print("VOX_ADAPTIVE " + json.dumps(observation), flush=True)
            if not passed:
                failures.append(trial.id)
    print(
        "VOX_ADAPTIVE "
        + json.dumps(
            {
                "completed": len(trials),
                "passed": len(trials) - len(failures),
                "failed": failures,
            }
        ),
        flush=True,
    )
    if failures:
        raise RuntimeError(f"adaptive semantics failed for {len(failures)} fixture(s)")


def latency_trials(root, split="blind"):
    rows = [json.loads(line) for line in (root / f"latency-{split}.jsonl").read_text().splitlines()]
    ids, groups, trials = set(), set(), []
    for row in rows:
        trial = Trial(**{key: row[key] for key in Trial.__dataclass_fields__ if key in row})
        if trial.id in ids or row["group"] in groups or not re.fullmatch(r"[a-zA-Z0-9_-]+", trial.id):
            raise ValueError(f"{trial.id}: invalid or repeated blind recording")
        kind = trial.cohort.rsplit("_", 1)[-1]
        if kind == "hold":
            if not (2000 <= trial.pause_ms <= 3000 and 0 < (trial.resume_sample or 0) < trial.last_word):
                raise ValueError(f"{trial.id}: invalid natural pause")
        elif kind != "normal" or trial.resume_sample is not None or not words(trial.expected):
            raise ValueError(f"{trial.id}: invalid ordinary turn")
        if split != "blind" and trial.language != "en":
            continue
        ids.add(trial.id)
        groups.add(row["group"])
        trials.append(trial)
    if {t.cohort.rsplit("_", 1)[-1] for t in trials} != {"normal", "hold"}:
        raise ValueError("paired replay requires ordinary turns and natural long holds")
    return trials


async def run_latency(root):
    trials = latency_trials(root)
    warmup = next(trial for trial in load_trials(root) if trial.id == next(iter(ENDPOINT_CONTROLS)))
    await wait_for_server()
    async with grpc.aio.insecure_channel("127.0.0.1:9090") as channel:
        await asyncio.wait_for(channel.channel_ready(), timeout=20)
        stub = ConversationServiceStub(channel)
        warm = await replay(stub, "rust", root, warmup, tail=45)
        if warm["first_reply_pcm_ms"] is None:
            raise RuntimeError("paired replay could not warm Kokoro")
        print("VOX_LATENCY " + json.dumps({"fixtures": fixture_digest(root, trials), "previews": True}), flush=True)
        for trial in trials:
            report = await replay(stub, "rust", root, trial)
            if trial.resume_sample is not None:
                resume_ms = trial.resume_sample * 1000 / RATE
                report["cutoff_before_resume"] = any(item["end_ms"] <= resume_ms for item in report["finals"])
            print("VOX_LATENCY " + json.dumps(report), flush=True)
        print("VOX_LATENCY " + json.dumps({"completed": len(trials)}), flush=True)


async def collect_endpoint_text(root):
    await wait_for_server()
    async with grpc.aio.insecure_channel("127.0.0.1:9090") as channel:
        await asyncio.wait_for(channel.channel_ready(), timeout=20)
        stub = ConversationServiceStub(channel)
        for split in ("fit", "validation"):
            trials = latency_trials(root, split)
            print(
                "VOX_TEXT "
                + json.dumps(
                    {
                        "split": split,
                        "fixtures": fixture_digest(root, trials),
                        "previews": True,
                    }
                ),
                flush=True,
            )
            for trial in trials:
                report = await replay(stub, "rust", root, trial, collect_text=True)
                print(
                    "VOX_TEXT "
                    + json.dumps(
                        {
                            "id": trial.id,
                            "cohort": trial.cohort,
                            "last_word_sample": trial.last_word,
                            "resume_sample": trial.resume_sample,
                            "previews": report["preview_text"],
                            "pcm_sha256": hashlib.sha256(read_pcm(root, trial)).hexdigest(),
                        }
                    ),
                    flush=True,
                )
            print("VOX_TEXT " + json.dumps({"split": split, "completed": len(trials)}), flush=True)


def latency_report(path):
    rows = [
        json.loads(line.removeprefix("VOX_LATENCY "))
        for line in path.read_text().splitlines()
        if line.startswith("VOX_LATENCY ")
    ]
    if len(rows) < 3 or rows[0].get("previews") is not True or rows[-1] != {"completed": len(rows) - 2}:
        raise ValueError(f"{path}: incomplete preview-enabled paired replay")
    trials = {item["id"]: item for item in rows[1:-1]}
    if len(trials) != len(rows) - 2:
        raise ValueError(f"{path}: repeated trial")
    return rows[0]["fixtures"], trials


def correct_trial(report):
    return report["exact"] and not report["rust_boundary_cutoff"]


def paired_latency(base, probe, normal, metric):
    complete = {
        name: {i for i in normal if correct_trial(arm[i]) and arm[i][metric] is not None}
        for name, arm in (("baseline", base), ("candidate", probe))
    }
    paired = complete["baseline"] & complete["candidate"]
    return {
        "paired": len(paired),
        "lost_baseline_cases": sorted(complete["baseline"] - complete["candidate"]),
        "coverage": {name: len(cases) for name, cases in complete.items()},
        **{
            name: {f"p{int(q * 100)}": percentile([arm[i][metric] for i in paired], q) for q in (0.5, 0.9)}
            for name, arm in (("baseline", base), ("candidate", probe))
        },
    }


def compare_latency(baseline, candidate):
    base_fingerprint, base = latency_report(baseline)
    candidate_fingerprint, probe = latency_report(candidate)
    if base_fingerprint != candidate_fingerprint or base.keys() != probe.keys():
        raise ValueError("paired replays did not use the same frozen recordings")
    normal = [trial for trial, item in base.items() if item["cohort"].endswith("_normal")]
    hold = [trial for trial, item in base.items() if item["cohort"].endswith("_hold")]
    if not normal or not hold or len(normal) + len(hold) != len(base):
        raise ValueError("paired replays lack an ordinary or long-hold cohort")
    accepted = True
    latency = {}
    for metric in ("first_reply_pcm_ms", "correct_final_ms"):
        limits = paired_latency(base, probe, normal, metric)
        latency[metric] = limits
        accepted &= (
            bool(limits["paired"])
            and not limits["lost_baseline_cases"]
            and all(limits["candidate"][q] <= limits["baseline"][q] for q in ("p50", "p90"))
        )
    outcomes = {
        name: {
            "long_cutoffs": sum(arm[i]["cutoff_before_resume"] for i in hold),
            "missing": sum(arm[i]["missing_final"] for i in arm),
            "duplicates": sum(arm[i]["duplicate_final"] for i in arm),
            "continuation_previews_revoked": sum(
                arm[i]["continuation_previews"] - arm[i]["unrevoked_continuation_previews"] for i in hold
            ),
            "continuation_previews_unrevoked": sum(arm[i]["unrevoked_continuation_previews"] for i in hold),
        }
        for name, arm in (("baseline", base), ("candidate", probe))
    }
    accepted &= outcomes["candidate"]["long_cutoffs"] < outcomes["baseline"]["long_cutoffs"]
    accepted &= all(outcomes["candidate"][key] <= outcomes["baseline"][key] for key in ("missing", "duplicates"))
    accepted &= outcomes["candidate"]["continuation_previews_revoked"] > 0
    accepted &= outcomes["candidate"]["continuation_previews_unrevoked"] == 0
    lost_holds = [i for i in hold if correct_trial(base[i]) and not correct_trial(probe[i])]
    accepted &= not lost_holds
    return {
        "accepted": accepted,
        "normal": len(normal),
        "long_holds": len(hold),
        "lost_correct_long_holds": lost_holds,
        "latency": latency,
        "outcomes": outcomes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=(
            "python",
            "rust",
            "bundled",
            "adaptive",
            "adaptive-locked",
            "compare",
            "latency",
            "compare-latency",
            "collect-endpoint-text",
        ),
    )
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    match (args.action, args.inputs):
        case "compare", [python, rust]:

            def rows(path):
                with path.open() as stream:
                    return [
                        json.loads(line.removeprefix("VOX_COMPARE "))
                        for line in stream
                        if line.startswith("VOX_COMPARE ")
                    ]

            compare(rows(python), rows(rust))
        case ("python" | "rust") as arm, [fixtures]:
            asyncio.run(run(arm, fixtures))
        case "bundled", [fixtures]:
            asyncio.run(run("rust", fixtures, bundled=True))
        case "adaptive", [fixtures]:
            asyncio.run(run_adaptive(fixtures))
        case "adaptive-locked", [fixtures]:
            asyncio.run(run("rust", fixtures, adaptive=True))
        case "latency", [fixtures]:
            asyncio.run(run_latency(fixtures))
        case "collect-endpoint-text", [fixtures]:
            asyncio.run(collect_endpoint_text(fixtures))
        case "compare-latency", [baseline, candidate]:
            report = compare_latency(baseline, candidate)
            print(json.dumps(report, indent=2))
            if not report["accepted"]:
                raise SystemExit(1)
        case _:
            parser.error("supply one fixture directory or two replay logs")


if __name__ == "__main__":
    main()
