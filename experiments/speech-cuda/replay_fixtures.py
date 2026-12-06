import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RATE = 16000
FRAME = 320
LEADING_SAMPLES = RATE // 4
TERMINALS = (
    "1320-122617-0014",
    "260-123286-0000",
    "7127-75947-0034",
    "3080-5032-0020",
    "AMI_EN2002a_H02_FEO072_0082025_0082238",
    "AMI_EN2002a_H02_FEO072_0026438_0026635",
)
CONTINUATIONS = ("1320-122617-0014", "260-123286-0000", "3080-5032-0020", "533-1066-0008")


@dataclass(frozen=True)
class Scenario:
    clip: str
    expected: str
    speech: np.ndarray
    pause_ms: int = 0
    resume_sample: int | None = None


def read_speech(path: Path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"unexpected audio format: {path.name}")
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    frames = [samples[index : index + FRAME].astype(np.float32) / 32768 for index in range(0, len(samples), FRAME)]
    levels = [float(np.sqrt(np.mean(frame * frame))) for frame in frames]
    threshold = min(0.01, max(levels) * 0.25)
    if threshold <= 0:
        raise ValueError(f"missing speech: {path.name}")
    audible = [index for index, rms in enumerate(levels) if rms >= threshold]
    return samples[audible[0] * FRAME : (audible[-1] + 1) * FRAME]


def insert_pause(samples, pause_ms):
    start = int(len(samples) * 0.35) // FRAME * FRAME
    end = int(len(samples) * 0.7)
    split = min(
        range(start, end, FRAME),
        key=lambda index: np.mean(samples[index - FRAME : index + FRAME].astype(np.float32) ** 2),
    )
    silence = np.zeros(pause_ms * RATE // 1000, dtype="<i2")
    return np.concatenate((samples[:split], silence, samples[split:])), split + len(silence)


def load_trials(directory: Path, pause_lengths=(500, 700, 1000)):
    references = {}
    for line in (directory / "clips.tsv").read_text().splitlines():
        name, _, expected = line.split("\t", 2)
        references[name] = expected
    speech = {name: read_speech(directory / f"{name}.wav") for name in set(TERMINALS + CONTINUATIONS)}
    trials = [Scenario(name, references[name], speech[name]) for name in TERMINALS]
    for name in CONTINUATIONS:
        for pause in pause_lengths:
            audio, resumed = insert_pause(speech[name], pause)
            trials.append(Scenario(name, references[name], audio, pause, resumed))
    return trials
