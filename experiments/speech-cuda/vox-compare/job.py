import argparse
import json
import re
import shlex

PYTHON_IMAGE = "ghcr.io/eleven-am/vox:v0.2.137@sha256:3e35d9eb1b92966cd9ee0b0f33b1b4aedddce758de7b7b049108abf72a883e71"
RUNTIME_CLASS = "nvidia"
GPU = "nvidia.com/gpu"
FIXTURES = ("/staged/compare-serve.sh", "/staged/replay")
RUST_MODELS = ("/staged/parakeet", "/staged/kokoro", "/staged/smart-turn.onnx")
WIRE_FIXTURES = ("/staged/compare-serve.sh", "/staged/parakeet/source.wav")
PYTHON_RUNTIME_ARCHIVE = "python-runtime.tar"
KOKORO_BOOTSTRAP = """
from pathlib import Path

from vox.core.adapter_resolution import AdapterResolver
from vox.core.model_resolution import resolve_catalog_entry
from vox.core.registry import ModelRegistry
from vox.core.store import BlobStore

home = Path("/assets/python-home")
resolver = AdapterResolver(home)
entry = ModelRegistry(BlobStore(home), resolver).lookup("kokoro-tts", "v1.0", explicit_tag=True)
if not entry:
    raise RuntimeError("Kokoro is missing from the Vox catalog")
selected = resolve_catalog_entry(entry, forced_variant="torch").entry
if not selected or selected.get("adapter") != "kokoro-tts-torch":
    raise RuntimeError("the Python baseline requires the Kokoro Torch adapter")
adapter = selected["adapter"]
if not resolver.ensure(adapter, selected["adapter_package"]):
    raise RuntimeError("could not install the Python baseline Kokoro adapter")
resolver.resolve(adapter)().prepare_runtime()
"""


def claim_name(run_id):
    return f"vox-compare-assets-{run_id}"


def assets_claim(run_id):
    return {
        "apiVersion": "v1",
        "kind": "PersistentVolumeClaim",
        "metadata": {"name": claim_name(run_id), "namespace": "default"},
        "spec": {
            "storageClassName": "blizzard-storage",
            "accessModes": ["ReadWriteOnce"],
            "resources": {"requests": {"storage": "12Gi"}},
        },
    }


def asset_volume(run_id, name="staged-assets"):
    return {"name": name, "persistentVolumeClaim": {"claimName": claim_name(run_id)}}


def batch_job(name, pod, deadline):
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": name, "namespace": "default"},
        "spec": {
            "backoffLimit": 0,
            "activeDeadlineSeconds": deadline,
            "ttlSecondsAfterFinished": 1800,
            "template": {"spec": {"restartPolicy": "Never", "automountServiceAccountToken": False, **pod}},
        },
    }


def copy_stage(build, paths):
    copy = "test -f /staged/staged; cp -R --no-preserve=mode,ownership " + " ".join(paths) + " /assets/"
    return {
        "name": "copy-inputs",
        "image": build,
        "command": ["/bin/bash", "-ec"],
        "args": [copy],
        "resources": {"requests": {"cpu": "250m", "memory": "512Mi"}, "limits": {"memory": "3Gi"}},
        "volumeMounts": [
            {"name": "assets", "mountPath": "/assets"},
            {"name": "staged-assets", "mountPath": "/staged", "readOnly": True},
        ],
    }


def scratch_volume():
    return {"name": "assets", "emptyDir": {"sizeLimit": "25Gi"}}


def preflight_job(build, run_id):
    stage = {
        "name": "stage",
        "image": build,
        "command": ["/bin/bash", "-ec"],
        "args": ["bash /opt/vox-compare/run.sh stage rust; touch /assets/staged"],
        "volumeMounts": [{"name": "staged-assets", "mountPath": "/assets"}],
        "resources": {"requests": {"cpu": "250m", "memory": "512Mi"}, "limits": {"memory": "3Gi"}},
    }
    devices = {
        "name": "gpu",
        "image": PYTHON_IMAGE,
        "command": ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"],
        "resources": {"limits": {GPU: 1}},
    }
    return batch_job(
        f"vox-compare-preflight-{run_id}",
        {
            "runtimeClassName": RUNTIME_CLASS,
            "initContainers": [stage, copy_stage(build, FIXTURES + RUST_MODELS)],
            "containers": [devices],
            "volumes": [scratch_volume(), asset_volume(run_id)],
        },
        1200,
    )


def python_runtime_job(run_id):
    prepare = {
        "name": "prepare",
        "image": PYTHON_IMAGE,
        "command": ["/bin/bash", "-ec"],
        "args": [
            "/usr/local/bin/vox-entrypoint.sh /home/vox/app/.venv/bin/python -B -c "
            + shlex.quote(KOKORO_BOOTSTRAP)
            + f"; tar -C /assets -cf /staged/{PYTHON_RUNTIME_ARCHIVE} python-home; touch /staged/python-ready"
        ],
        "env": [{"name": "VOX_HOME", "value": "/assets/python-home"}, {"name": "CUDA_VISIBLE_DEVICES", "value": ""}],
        "resources": {"requests": {"cpu": "250m", "memory": "1Gi"}, "limits": {"cpu": "2", "memory": "6Gi"}},
        "volumeMounts": [{"name": "assets", "mountPath": "/assets"}, {"name": "staged-python", "mountPath": "/staged"}],
    }
    return batch_job(
        f"vox-compare-python-runtime-{run_id}",
        {
            "containers": [prepare],
            "volumes": [scratch_volume(), asset_volume(run_id, "staged-python")],
        },
        1200,
    )


def copy_python_runtime(build):
    return {
        "name": "copy-python-runtime",
        "image": build,
        "command": ["/bin/bash", "-ec"],
        "args": [
            "test -f /staged/python-ready; "
            f"tar --no-same-owner --no-same-permissions -C /assets -xf /staged/{PYTHON_RUNTIME_ARCHIVE}"
        ],
        "resources": {"requests": {"cpu": "250m", "memory": "512Mi"}, "limits": {"memory": "3Gi"}},
        "volumeMounts": [
            {"name": "assets", "mountPath": "/assets"},
            {"name": "staged-python", "mountPath": "/staged", "readOnly": True},
        ],
    }


def replay_job(arm, build, run_id, runtime_id=None):
    paths = FIXTURES + RUST_MODELS if arm == "rust" else FIXTURES
    return comparison_job(
        build, run_id, server_arm=arm, server_image=PYTHON_IMAGE if arm == "python" else build,
        paths=paths, client_action=arm, job_kind=arm, runtime_id=runtime_id,
    )


def wire_contract_job(arm, build, run_id, *, runtime_id=None, compatibility_image=None):
    if arm not in ("python", "rust"):
        raise ValueError("wire comparison requires the Python or Rust arm")
    if arm == "python" and (not runtime_id or compatibility_image):
        raise ValueError("wire Python requires its staged runtime only")
    if arm == "rust" and (not compatibility_image or runtime_id):
        raise ValueError("wire Rust requires its compatibility image only")
    return comparison_job(
        build, run_id, server_arm="compatibility" if arm == "rust" else arm,
        server_image=compatibility_image if arm == "rust" else PYTHON_IMAGE,
        paths=WIRE_FIXTURES, client_action="wire-contract", job_kind=f"wire-{arm}",
        runtime_id=runtime_id,
    )


def comparison_job(build, run_id, *, server_arm, server_image, paths, client_action, job_kind, runtime_id):
    server = {
        "name": "vox",
        "image": server_image,
        "command": ["/bin/bash", "/assets/compare-serve.sh", server_arm],
        "resources": {
            "requests": {"cpu": "500m", "memory": "1Gi", "ephemeral-storage": "5Gi"},
            "limits": {"cpu": "4", "memory": "24Gi" if server_arm == "python" else "6Gi", "ephemeral-storage": "28Gi", GPU: 1},
        },
    }
    replay = {
        "name": "replay",
        "image": build,
        "args": [client_action],
        "resources": {"requests": {"cpu": "250m", "memory": "128Mi"}, "limits": {"memory": "512Mi"}},
    }
    for container in (server, replay):
        container["volumeMounts"] = [{"name": "assets", "mountPath": "/assets"}]
    stages = [copy_stage(build, paths)]
    volumes = [scratch_volume(), asset_volume(run_id)]
    if server_arm == "python" and runtime_id:
        stages.append(copy_python_runtime(build))
        volumes.append(asset_volume(runtime_id, "staged-python"))
        server["command"] = [
            "/bin/bash",
            "-ec",
            "chown -R vox:vox /assets/python-home; exec /bin/bash /assets/compare-serve.sh python",
        ]
    return batch_job(
        f"vox-compare-{job_kind}-{run_id}",
        {
            "runtimeClassName": RUNTIME_CLASS,
            "initContainers": stages,
            "containers": [server, replay],
            "volumes": volumes,
        },
        4200,
    )


def adaptive_fixtures_command(latency=False):
    script = "/harness/rust-turn-fixtures.py"
    selector = (
        f"PYTHONPATH=/opt/vox-gpu-fixtures python3 -B {script} /assets/original /assets/replay "
        "/assets/validation-00000-of-00002.parquet /assets/validation-00001-of-00002.parquet "
        "--language es /assets/es-validation-00000-of-00001.parquet "
        "--language fr /assets/fr-validation-00000-of-00001.parquet"
    )
    prepare = f"bash /opt/vox-gpu-fixtures/live-grpc.sh check-fixtures; {selector} --holdout --fresh"
    if not latency:
        return prepare
    sources = (
        "locked-exclusions.jsonl",
        "adaptive-exclusions.jsonl",
        "calibration/calibration-fit.jsonl",
        "calibration/calibration-validation.jsonl",
    )
    exclusions = " ".join(f"--latency-exclude /assets/replay/{name}" for name in sources)
    return (
        f"{prepare} --calibration-per-language "
        ' "$(jq -er .adaptive.calibration_per_language /harness/turn-replay/fixtures.json)"; '
        f"{selector} {exclusions}"
    )


def isolated_job(action, image, client, run_id):
    assets = {"name": "assets", "mountPath": "/assets"}
    harness = {"name": "harness", "mountPath": "/harness", "readOnly": True}
    fixtures = {
        "name": "fixtures",
        "image": client,
        "command": ["/bin/bash", "/opt/vox-gpu-fixtures/live-grpc.sh", "check-fixtures"],
        "volumeMounts": [assets, harness],
    }
    if action in ("adaptive", "latency"):
        fixtures["command"] = ["/bin/bash", "-ec"]
        fixtures["args"] = [adaptive_fixtures_command(latency=action == "latency")]
    return batch_job(
        f"vox-compare-{action}-{run_id}",
        {
            "runtimeClassName": RUNTIME_CLASS,
            "initContainers": [
                fixtures,
                {
                    "name": "reference",
                    "image": image,
                    "command": ["espeak-ng", "-w", "/assets/chatterbox-smoke.wav", "This is a synthetic test voice."],
                    "volumeMounts": [assets],
                },
            ],
            "containers": [
                {
                    "name": "vox",
                    "image": image,
                    "command": ["/bin/bash", "/harness/serve.sh", "bundled"],
                    "resources": {
                        "requests": {"cpu": "500m", "memory": "1Gi"},
                        "limits": {"cpu": "4", "memory": "6Gi", GPU: 1},
                    },
                    "volumeMounts": [assets, harness],
                },
                {
                    "name": "replay",
                    "image": client,
                    "command": [
                        "/bin/bash",
                        "-ec",
                        "trap 'touch /assets/client-done' EXIT; "
                        f"PYTHONPATH=/opt/vox-compare python -B /harness/replay.py {action} /assets/replay",
                    ],
                    "resources": {
                        "requests": {"cpu": "250m", "memory": "128Mi"},
                        "limits": {"memory": "512Mi"},
                    },
                    "volumeMounts": [assets, harness],
                },
            ],
            "volumes": [scratch_volume(), isolated_harness(action, run_id)],
        },
        4200,
    )


def isolated_harness(action, run_id):
    config = {"name": f"vox-compare-{action}-{run_id}"}
    if action in ("adaptive", "latency"):
        config["items"] = [
            {"key": "serve.sh", "path": "serve.sh"},
            {"key": "replay.py", "path": "replay.py"},
            {"key": "transcript.py", "path": "transcript.py"},
            {"key": "rust-turn-fixtures.py", "path": "rust-turn-fixtures.py"},
            {"key": "fixtures.json", "path": "turn-replay/fixtures.json"},
        ]
    return {"name": "harness", "configMap": config}


def bundled_job(image, client, run_id):
    return isolated_job("bundled", image, client, run_id)


def adaptive_job(image, client, run_id):
    return isolated_job("adaptive", image, client, run_id)


def adaptive_locked_job(image, client, run_id):
    return isolated_job("adaptive-locked", image, client, run_id)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=(
            "assets",
            "preflight",
            "python-runtime",
            "python",
            "rust",
            "wire-python",
            "wire-rust",
            "bundled",
            "adaptive",
            "adaptive-locked",
            "latency",
        ),
    )
    parser.add_argument("image")
    parser.add_argument("run_id")
    parser.add_argument("--python-runtime-id")
    parser.add_argument("--client-image")
    parser.add_argument("--compatibility-image")
    args = parser.parse_args()
    image_pattern = r"ghcr\.io/eleven-am/speech-cuda-probes@sha256:[a-f0-9]{64}"
    if not re.fullmatch(image_pattern, args.image):
        parser.error("provide the benchmark image by digest")
    if args.action == "wire-rust":
        if not re.fullmatch(image_pattern, args.compatibility_image or ""):
            parser.error("provide the Rust compatibility image by digest")
    elif args.compatibility_image is not None:
        parser.error("--compatibility-image is only for wire-rust")
    if args.action in ("bundled", "adaptive", "adaptive-locked", "latency"):
        if not re.fullmatch(image_pattern, args.client_image or ""):
            parser.error("provide the existing replay client image by digest")
    elif args.client_image is not None:
        parser.error("--client-image is only for a bundled or adaptive replay")
    if not re.fullmatch(r"[a-z0-9]{6,12}", args.run_id):
        parser.error("run_id must be 6–12 lowercase ASCII letters or digits")
    python_arm = args.action in ("python", "wire-python")
    if args.python_runtime_id is not None and (
        not python_arm or not re.fullmatch(r"[a-z0-9]{6,12}", args.python_runtime_id)
    ):
        parser.error("--python-runtime-id is only for the Python arm and must be a valid run ID")
    if python_arm and args.python_runtime_id is None:
        parser.error("run the isolated python-runtime preflight and provide --python-runtime-id")
    if args.action == "assets":
        manifest = assets_claim(args.run_id)
    elif args.action == "preflight":
        manifest = preflight_job(args.image, args.run_id)
    elif args.action == "python-runtime":
        manifest = python_runtime_job(args.run_id)
    elif args.action in ("wire-python", "wire-rust"):
        manifest = wire_contract_job(
            args.action.removeprefix("wire-"), args.image, args.run_id,
            runtime_id=args.python_runtime_id, compatibility_image=args.compatibility_image,
        )
    elif args.action == "bundled":
        manifest = bundled_job(args.image, args.client_image, args.run_id)
    elif args.action == "adaptive":
        manifest = adaptive_job(args.image, args.client_image, args.run_id)
    elif args.action == "adaptive-locked":
        manifest = adaptive_locked_job(args.image, args.client_image, args.run_id)
    elif args.action == "latency":
        manifest = isolated_job(args.action, args.image, args.client_image, args.run_id)
    else:
        manifest = replay_job(args.action, args.image, args.run_id, args.python_runtime_id)
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
