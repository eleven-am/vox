import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import time
import wave


STAGES = ("speech_encoder", "token_embedder", "language_model", "conditional_decoder")
CASES = ("short", "sentences", "names")
PLACEMENT = re.compile(
    r"^placement (\w+)\s+(?:All nodes|Node\(s\)) placed on \[(\w+)\]\. Number of nodes: (\d+)"
)


def verify_placement(log):
    observed = {}
    for line in log.splitlines():
        match = PLACEMENT.match(line)
        if match:
            stage, provider, count = match.groups()
            counts = observed.setdefault(stage, {})
            counts[provider] = counts.get(provider, 0) + int(count)
    if set(observed) != set(STAGES):
        raise ValueError(f"incomplete placement evidence: {observed}")
    for stage, counts in observed.items():
        cpu = counts.get("CPUExecutionProvider", 0)
        cuda = counts.get("CUDAExecutionProvider", 0)
        if stage == "token_embedder":
            if not cpu or cuda:
                raise ValueError(f"unexpected token embedding placement: {counts}")
        elif not cuda:
            raise ValueError(f"{stage} has no CUDA nodes: {counts}")
    return observed


def device_mib(device):
    value = subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=3,
    )
    return int(value.strip())


def process_tree_kib(pid):
    try:
        root = Path("/proc") / str(pid)
        status = (root / "status").read_text()
        rss = re.search(r"^VmRSS:\s+(\d+)", status, re.M)
        children = set()
        for task in (root / "task").iterdir():
            try:
                children.update(map(int, (task / "children").read_text().split()))
            except FileNotFoundError:
                pass
        return (int(rss[1]) if rss else 0) + sum(map(process_tree_kib, children))
    except (FileNotFoundError, ProcessLookupError):
        return 0


def benchmark(arm, command, output, env):
    device = env["CUDA_VISIBLE_DEVICES"]
    baseline = device_mib(device)
    peak_device, peak_rss = baseline, 0
    deadline = time.monotonic() + 1800
    with (output / f"{arm}.jsonl").open("w") as timings, (output / f"{arm}.log").open("w") as logs:
        with subprocess.Popen(command, stdout=timings, stderr=logs, env=env, start_new_session=True) as process:
            try:
                while process.poll() is None:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"{arm} exceeded its 30-minute benchmark budget")
                    peak_rss = max(peak_rss, process_tree_kib(process.pid))
                    peak_device = max(peak_device, device_mib(device))
                    time.sleep(0.10)
            finally:
                if process.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
            if process.returncode:
                raise RuntimeError(f"{arm} exited with status {process.returncode}; see {logs.name}")
    rows = [json.loads(line) for line in (output / f"{arm}.jsonl").read_text().splitlines() if line.startswith("{")]
    result = summarize(arm, rows)
    result.update({
        "device_uuid": device,
        "sampled_process_tree_rss_mib": peak_rss / 1024,
        "device_baseline_mib": baseline,
        "sampled_device_peak_mib": peak_device,
        "sampled_device_delta_mib": peak_device - baseline,
    })
    return result


def summarize(arm, rows):
    cold = [row for row in rows if row.get("cold") is True]
    if len(cold) != 1 or cold[0]["case"] != "short":
        raise ValueError(f"{arm}: expected one cold short reply")
    durations = {}
    for case in CASES:
        warm = [row for row in rows if row.get("case") == case and row.get("cold") is False]
        if sorted(row["run"] for row in warm) != list(range(1, 11)):
            raise ValueError(f"{arm}/{case}: missing or duplicate warm replies")
        durations[case] = {
            metric: {"median": statistics.median(row[metric] for row in warm), "max": max(row[metric] for row in warm)}
            for metric in ("first_audio_ms", "complete_ms")
        }
    load = next((row for row in rows if "case" not in row), None)
    if load is None:
        raise ValueError(f"{arm}: missing model or adapter readiness")
    ready_ms = load["model_load_ms"] if "model_load_ms" in load else load["adapter_ready_ms"]
    return {
        "arm": arm,
        "cold": cold[0],
        "load_then_first_audio_ms": ready_ms + cold[0]["first_audio_ms"],
        "warm": durations,
        "load": load,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path, help="directory with chatterbox/, pocket/, and kokoro/")
    parser.add_argument("reference", type=Path, help="one consented mono WAV used by both cloning engines")
    parser.add_argument("output", type=Path, help="new directory for timing logs and listening samples")
    parser.add_argument("--gpu-uuid", required=True, help="visible GPU UUID from nvidia-smi -L")
    args = parser.parse_args()
    validate_reference(args.reference)
    args.output.mkdir()
    args.output = args.output.resolve()
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": args.gpu_uuid}
    environment.pop("VOX_CHATTERBOX_PLACEMENT", None)
    baseline_environment = {
        **environment,
        "LD_LIBRARY_PATH": "/opt/sherpa/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64",
    }
    results = []
    for arm in ("chatterbox", "pocket", "kokoro"):
        inputs = [args.models / arm, args.reference, args.output]
        command = ["chatterbox", *inputs] if arm == "chatterbox" else ["baseline", arm, *inputs]
        result = {"arm": arm}
        try:
            result = benchmark(arm, command, args.output, environment if arm == "chatterbox" else baseline_environment)
            if arm == "chatterbox":
                tracing = args.output / "placement"
                tracing.mkdir()
                trace_log = args.output / "placement.log"
                with trace_log.open("w") as logs:
                    subprocess.run(
                        ["chatterbox", args.models / arm, args.reference, tracing],
                        stdout=logs, stderr=logs, check=True, timeout=300,
                        env={**environment, "VOX_CHATTERBOX_PLACEMENT": "1"},
                    )
                result["graph_node_placement"] = verify_placement(trace_log.read_text())
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            result["failure"] = str(error)
        results.append(result)
    print(json.dumps(results, indent=2))
    return int(any("failure" in result for result in results))


def validate_reference(path):
    with wave.open(str(path), "rb") as reference:
        rate = reference.getframerate()
        if not (
            reference.getnchannels() == 1
            and reference.getsampwidth() == 2
            and 8000 <= rate <= 48000
            and rate <= reference.getnframes() <= 3 * rate
            and path.stat().st_size <= 512 * 1024
        ):
            raise ValueError("the shared reference must be a mono PCM16 WAV, 1–3 seconds at 8–48 kHz")


if __name__ == "__main__":
    sys.exit(main())
