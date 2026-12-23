import copy
import json
import re
import statistics
import sys
import time
from pathlib import Path

from vox_parakeet.nemo_adapter import DEFAULT_MODEL_ID, _install_nemo_runtime
from vox_parakeet.nemo_worker import load_model, transcribe

PHRASES = ["Parakeet", "parakeets", "Vox", "Forseti", "Kubernetes"]


def has_phrase(text: str, phrase: str) -> bool:
    return bool(re.search(rf"\b{re.escape(phrase)}\b", text, flags=re.IGNORECASE))


def describe_cuda_model(model):
    parameter = next(model.parameters())
    if parameter.device.type != "cuda":
        raise RuntimeError(f"phrase boosting test needs CUDA; got {parameter.device}")
    print(f"phrase_model_device={parameter.device}", flush=True)


def decoded_terms(model, cases, mode):
    results = []
    transcribe(model, str(cases[0][0]), word_timestamps=False)
    for path, target, spoken in cases:
        started = time.monotonic()
        text = transcribe(model, str(path), word_timestamps=False)["text"]
        allowed = {target.casefold()} if spoken else set()
        unexpected = [phrase for phrase in PHRASES if phrase.casefold() not in allowed and has_phrase(text, phrase)]
        row = {
            "mode": mode,
            "case": path.stem,
            "target": target,
            "expected": spoken,
            "recognized": has_phrase(text, target),
            "unexpected_terms": unexpected,
            "decode_ms": round((time.monotonic() - started) * 1000, 1),
            "transcript": text,
        }
        results.append(row)
        print("phrase_case=" + json.dumps(row), flush=True)
    positives = [row for row in results if row["expected"]]
    negatives = [row for row in results if not row["expected"]]
    print("phrase_summary=" + json.dumps({
        "mode": mode, "positive_cases": len(positives), "negative_cases": len(negatives),
        "recognized_targets": sum(row["recognized"] for row in positives),
        "negative_clips_with_insertions": sum(bool(row["unexpected_terms"]) for row in negatives),
        "positive_clips_with_extra_terms": sum(bool(row["unexpected_terms"]) for row in positives),
        "median_ms": statistics.median(row["decode_ms"] for row in results),
    }), flush=True)


def configure_decoder(model, *, boosted):
    from omegaconf import open_dict

    decoding = copy.deepcopy(model.cfg.decoding)
    with open_dict(decoding):
        decoding.strategy = "greedy_batch"
        with open_dict(decoding.greedy):
            decoding.greedy.use_cuda_graph_decoder = False
            decoding.greedy.boosting_tree_alpha = 1.5 if boosted else 0.0
            decoding.greedy.boosting_tree = {
                "key_phrases_list": PHRASES if boosted else None,
                "context_score": 1.0,
                "depth_scaling": 2.0,
                "use_triton": False,
            }
    model.change_decoding_strategy(decoding)


def run_phrase_boosting(fixtures: Path):
    directory = fixtures / "phrases"
    cases = []
    for line in (directory / "cases.tsv").read_text().splitlines():
        name, target, label = line.split("\t")
        cases.append((directory / f"{name}.wav", target, label == "spoken"))
    if {case[2] for case in cases} != {True, False}:
        raise ValueError("phrase fixture needs both positives and distractors")
    sys.path.insert(0, str(_install_nemo_runtime()))
    model = load_model(DEFAULT_MODEL_ID, None, "cuda")
    describe_cuda_model(model)
    configure_decoder(model, boosted=False)
    decoded_terms(model, cases, "baseline")
    configure_decoder(model, boosted=True)
    decoded_terms(model, cases, "boosted")


if __name__ == "__main__":
    run_phrase_boosting(Path(sys.argv[1]))
