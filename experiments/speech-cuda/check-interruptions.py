import asyncio
import json
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vox.conversation import (
    EvidenceBasedInterruptDetector,
    HeuristicInterruptClassifier,
    InterruptionDecisionAction,
    resolve_turn_policy,
)
from vox.conversation.audio_history import ConversationAudioHistory
from vox.conversation.audio_output import ResponseAudioOutput
from vox.streaming.types import TARGET_SAMPLE_RATE, StreamTranscript


@dataclass(frozen=True)
class Trial:
    name: str
    microphone: np.ndarray
    assistant: np.ndarray
    assistant_text: str
    partial: str
    final: str
    should_interrupt: bool
    retry: str | None = None


@dataclass(frozen=True)
class Outcome:
    confirmed: bool
    partial_cancel_ms: int | None
    echo: bool
    held: bool
    resumed: bool


def load_pcm(path: Path):
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, TARGET_SAMPLE_RATE):
            raise ValueError(f"{path.name} must be 16 kHz mono PCM16")
        return np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").astype(np.float32) / 32768


def calibrate(audio, rms):
    return audio * (rms / np.sqrt(np.mean(audio * audio)))


def decision_trials(fixtures: Path):
    first = load_pcm(fixtures / "1320-122617-0014.wav")
    second = load_pcm(fixtures / "260-123286-0000.wav")
    sample_count = TARGET_SAMPLE_RATE // 2
    talking = calibrate(second[TARGET_SAMPLE_RATE : TARGET_SAMPLE_RATE + sample_count], 0.06)
    assistant = calibrate(first[TARGET_SAMPLE_RATE : TARGET_SAMPLE_RATE * 2], 0.06)
    echo_index = len(assistant) - sample_count - 613
    echo = assistant[echo_index : echo_index + sample_count] * 0.4
    overlap = talking + echo
    brief_noise = np.zeros(sample_count, dtype=np.float32)
    noise = np.random.default_rng(42).standard_normal(sample_count // 5, dtype=np.float32)
    brief_noise[: noise.size] = noise * 0.09 * np.hanning(noise.size)
    assistant_text = "they drew back a little from the entrance"
    return (
        Trial("genuine_overlap", overlap, assistant, assistant_text, "please stop", "please stop now", True),
        Trial("wait", talking, assistant, assistant_text, "wait", "wait", True),
        Trial("stop", talking, assistant, assistant_text, "stop", "stop", True),
        Trial("two_word_echo", echo, assistant, assistant_text, "they drew", "they drew back", False),
        Trial("mistranscribed_echo", echo, assistant, assistant_text, "stay true", "they drew back", False),
        Trial("text_echo", echo, assistant, assistant_text, "they drew back", "they drew back", False),
        Trial("brief_cough_like_noise", brief_noise, assistant, assistant_text, "", "", False),
        Trial("one_word_backchannel", talking, assistant, assistant_text, "mm-hmm", "", False),
        Trial("two_word_backchannel", talking, assistant, assistant_text, "yeah okay", "yeah okay", False),
        Trial("cough_with_hallucinated_partial", brief_noise, assistant, assistant_text, "hold on", "", False),
        Trial("genuine_retry", overlap, assistant, assistant_text, "please", "please stop now", True, "please stop"),
        Trial("echo_retry", echo, assistant, assistant_text, "they", "they drew back", False, "they drew"),
    )


async def observe_partial(detector, candidate, trial, echo, text, at_ms):
    return await detector.observe_partial(
        StreamTranscript(text=text, is_partial=True, utterance_id=candidate.utterance_id, audio_duration_ms=at_ms),
        cumulative_transcript=text,
        assistant_text=trial.assistant_text,
        output_echo=echo,
        now=at_ms / 1000,
    )


async def evaluate(trial: Trial, *, protect_partial: bool, early: bool) -> Outcome:
    policy = resolve_turn_policy("browser_default")[1]
    detector = EvidenceBasedInterruptDetector(policy=policy, classifier=HeuristicInterruptClassifier())
    history = ConversationAudioHistory()
    history.replace_mic(trial.microphone)
    history.replace_output(trial.assistant)
    echo = history.looks_like_current_output_echo()
    candidate = detector.begin(utterance_id=1, started_at=0.0, assistant_text=trial.assistant_text)
    output = ResponseAudioOutput()
    held = output.pause(owner=candidate.candidate_id)
    if early and not (protect_partial and echo):
        for at_ms, text in ((500, trial.partial), (850, trial.retry)):
            if not text:
                continue
            partial = await observe_partial(detector, candidate, trial, echo, text, at_ms)
            if partial.action is InterruptionDecisionAction.CONFIRM:
                output.flush()
                return Outcome(True, at_ms, echo, held, False)
    stop_ms = 850 if trial.retry is not None else 500
    detector.mark_speech_stopped(utterance_id=candidate.utterance_id, stopped_at=stop_ms / 1000, expects_transcript=True)
    final = await detector.observe_final(
        StreamTranscript(text=trial.final, utterance_id=candidate.utterance_id, audio_duration_ms=stop_ms),
        assistant_text=trial.assistant_text,
        output_echo=echo,
        audio=trial.microphone,
        sample_rate=TARGET_SAMPLE_RATE,
        now=(stop_ms + policy.vad_min_silence_ms) / 1000,
    )
    confirmed = final.action is InterruptionDecisionAction.CONFIRM
    if confirmed:
        output.flush()
        return Outcome(True, None, echo, held, False)
    resumed = output.finish_resume(owner=candidate.candidate_id)
    return Outcome(False, None, echo, held, resumed)


async def main(fixtures: Path):
    trials = decision_trials(fixtures)
    summary = {}
    for mode, early, guard in (("final_only", False, False), ("early_unguarded", True, False), ("early_echo_guard", True, True)):
        false_cancels = []
        misses = []
        early_cancels = []
        reversible_holds = 0
        resumes = 0
        for trial in trials:
            outcome = await evaluate(trial, protect_partial=guard, early=early)
            reversible_holds += outcome.held
            resumes += outcome.resumed
            if outcome.confirmed and not trial.should_interrupt:
                false_cancels.append(trial.name)
            if not outcome.confirmed and trial.should_interrupt:
                misses.append(trial.name)
            if outcome.partial_cancel_ms is not None and trial.should_interrupt:
                early_cancels.append(trial.name)
            print("interruption_case=" + json.dumps({
                "mode": mode, "case": trial.name, "echo": outcome.echo,
                "cancel": outcome.confirmed, "partial_cancel_ms": outcome.partial_cancel_ms
            }))
        summary[mode] = {
            "false_cancels": false_cancels,
            "misses": misses,
            "genuine_early_cancels": early_cancels,
            "simulated_reversible_holds": reversible_holds,
            "simulated_resumes": resumes,
            "negative_cases": sum(not trial.should_interrupt for trial in trials),
            "positive_cases": sum(trial.should_interrupt for trial in trials),
        }
    guarded = summary["early_echo_guard"]
    unguarded = summary["early_unguarded"]
    for echo_case in ("two_word_echo", "mistranscribed_echo", "echo_retry"):
        if echo_case not in unguarded["false_cancels"] or echo_case in guarded["false_cancels"]:
            raise AssertionError(f"{echo_case}: failed to exercise the echo regression")
    if not {"genuine_overlap", "genuine_retry"} <= set(guarded["genuine_early_cancels"]):
        raise AssertionError("genuine overlap did not produce an early cancellation")
    print("interruption_summary=" + json.dumps(summary))


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
