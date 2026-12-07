import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from pipecat_features import compute_whisper_log_mel_features

RATE = 16000
WINDOW = 8 * RATE


def reference_features(audio):
    samples = audio[-WINDOW:]
    audio = np.pad(samples, (WINDOW - len(samples), 0))
    return compute_whisper_log_mel_features(audio, do_normalize=True)


def check_snapshot(session, binary, model, path, audio, label):
    sf.write(path, audio, RATE, subtype="PCM_16")
    samples = audio.astype(np.float32) / 32768
    features = reference_features(samples)
    expected = session.run(None, {"input_features": features[np.newaxis]})[0].item()
    actual = float(subprocess.check_output([binary, "score", model, path], text=True).strip())
    delta = abs(expected - actual)
    if not np.isfinite([expected, actual]).all() or delta > 0.02 or (actual > 0.5) != (expected > 0.5):
        feature_path = path.with_suffix(".f32le")
        features.astype("<f4", copy=False).tofile(feature_path)
        same_input = float(subprocess.check_output([binary, "score-features", model, feature_path], text=True))
        raise ValueError(
            f"Smart Turn parity failed: {label} reference={expected:.8f} rust={actual:.8f} "
            f"rust_with_reference_features={same_input:.8f} "
            f"runtime_delta={abs(expected - same_input):.8f} frontend_delta={abs(actual - same_input):.8f}"
        )
    return delta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("fixtures", type=Path)
    args = parser.parse_args()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.model), sess_options=options, providers=["CPUExecutionProvider"])
    differences = []
    with tempfile.TemporaryDirectory(prefix="vox-turn-reference-") as temp:
        path = Path(temp) / "snapshot.wav"
        for line in (args.fixtures / "manifest.jsonl").read_text().splitlines():
            trial = json.loads(line)
            audio, rate = sf.read(args.fixtures / f"{trial['id']}.wav", dtype="int16")
            if rate != RATE or audio.ndim != 1:
                raise ValueError(f"unexpected fixture format: {trial['id']}")
            boundaries = [("end", len(audio))]
            if trial.get("resume_sample"):
                before_pause = trial["resume_sample"] - round(trial["pause_ms"] * RATE / 1000)
                boundaries.append(("hold", before_pause))
            for kind, boundary in boundaries:
                if boundary <= 0:
                    raise ValueError(f"missing speech at cut point: {trial['id']}")
                for tail_ms in (200, 432):
                    snapshot = np.pad(audio[:boundary], (0, tail_ms * RATE // 1000))
                    label = f"fixture={trial['id']} boundary={kind} sample={boundary} tail_ms={tail_ms}"
                    differences.append(check_snapshot(session, args.binary, args.model, path, snapshot, label))
    if not differences:
        raise ValueError("no parity snapshots")
    print(json.dumps({"parity_snapshots": len(differences), "maximum_probability_delta": max(differences)}))


if __name__ == "__main__":
    main()
