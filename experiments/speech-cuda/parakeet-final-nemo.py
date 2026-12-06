import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


def load_audio(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"{path.name} is not mono 16 kHz PCM16")
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    if samples.size < SAMPLE_RATE:
        raise ValueError(f"{path.name} is too short to avoid NeMo's minimum-duration padding")
    return samples.astype(np.float32) / 32768


def load_clips(directory: Path) -> list[tuple[str, np.ndarray]]:
    clips = []
    for row in (directory / "clips.tsv").read_text().splitlines():
        clip_id, _, _ = row.split("\t", 2)
        clips.append((clip_id, load_audio(directory / f"{clip_id}.wav")))
    return clips


def decode_text(model, samples: np.ndarray) -> str:
    results = model.transcribe(audio=[samples], batch_size=1, verbose=False)
    if isinstance(results, tuple):
        results = results[0]
    if len(results) != 1:
        raise RuntimeError(f"expected one NeMo transcription, got {len(results)}")
    text = getattr(results[0], "text", results[0])
    if not isinstance(text, str):
        raise RuntimeError("NeMo did not return a transcript")
    return text.strip()


def run(checkpoint: Path, fixtures: Path) -> None:
    import torch
    from vox_parakeet.nemo_adapter import DEFAULT_MODEL_ID
    from vox_parakeet.nemo_worker import load_model

    clips = load_clips(fixtures)
    pass_count = int((fixtures / "final-passes").read_text())
    if pass_count < 1:
        raise ValueError("final comparison requires at least one measured pass")
    model = load_model(DEFAULT_MODEL_ID, str(checkpoint), "cuda")
    if model.cfg.preprocessor.sample_rate != SAMPLE_RATE:
        raise RuntimeError("NeMo checkpoint does not use 16 kHz audio")
    if "sample_rate" not in model.cfg:
        model.sample_rate = SAMPLE_RATE
    parameter = next(model.parameters())
    device = parameter.device
    if device.type != "cuda":
        raise RuntimeError(f"NeMo benchmark requires CUDA, got {device}")
    print(f"nemo_device={torch.cuda.get_device_name(device)} dtype={parameter.dtype} numpy={np.__version__}", flush=True)

    decode_text(model, clips[0][1])
    torch.cuda.synchronize(device)
    for pass_number in range(1, pass_count + 1):
        for clip_id, samples in clips:
            started = time.monotonic()
            text = decode_text(model, samples)
            torch.cuda.synchronize(device)
            elapsed_ms = (time.monotonic() - started) * 1000
            row = {
                "id": clip_id,
                "pass": pass_number,
                "samples": samples.size,
                "decode_ms": elapsed_ms,
                "text": text,
            }
            print(f"final_decode={json.dumps(row)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("fixtures", type=Path)
    arguments = parser.parse_args()
    run(arguments.checkpoint, arguments.fixtures)
