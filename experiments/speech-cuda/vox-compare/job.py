import argparse
import json
import re

PYTHON_IMAGE = "ghcr.io/eleven-am/vox:v0.2.137@sha256:3e35d9eb1b92966cd9ee0b0f33b1b4aedddce758de7b7b049108abf72a883e71"


def job(arm, build, run_id):
    staging = {
        "name": "stage", "image": build, "args": ["stage", arm],
        "resources": {"requests": {"cpu": "250m", "memory": "512Mi"},
                      "limits": {"memory": "3Gi"}},
    }
    server = {
        "name": "vox", "image": PYTHON_IMAGE if arm == "python" else build,
        "command": ["/bin/bash", "/assets/compare-serve.sh", arm],
        "resources": {
            "requests": {"cpu": "500m", "memory": "1Gi", "ephemeral-storage": "5Gi"},
            "limits": {"cpu": "4", "memory": "24Gi" if arm == "python" else "6Gi",
                       "ephemeral-storage": "28Gi", "nvidia.com/gpu": 1},
        },
    }
    replay = {
        "name": "replay", "image": build, "args": [arm],
        "resources": {"requests": {"cpu": "250m", "memory": "128Mi"},
                      "limits": {"memory": "512Mi"}},
    }
    for container in (server, replay, staging):
        container["volumeMounts"] = [{"name": "assets", "mountPath": "/assets"}]
    return {
        "apiVersion": "batch/v1", "kind": "Job",
        "metadata": {"name": f"vox-compare-{arm}-{run_id}", "namespace": "default"},
        "spec": {
            "backoffLimit": 0, "activeDeadlineSeconds": 4200, "ttlSecondsAfterFinished": 1800,
            "template": {"spec": {
                "restartPolicy": "Never", "automountServiceAccountToken": False,
                "initContainers": [staging], "containers": [server, replay],
                "volumes": [{"name": "assets", "emptyDir": {"sizeLimit": "25Gi"}}],
            }},
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("python", "rust"))
    parser.add_argument("image")
    parser.add_argument("run_id")
    args = parser.parse_args()
    if not re.fullmatch(r"ghcr\.io/eleven-am/speech-cuda-probes@sha256:[a-f0-9]{64}", args.image):
        parser.error("provide the benchmark image by digest")
    if not re.fullmatch(r"[a-z0-9]{6,12}", args.run_id):
        parser.error("run_id must be 6–12 lowercase ASCII letters or digits")
    print(json.dumps(job(args.arm, args.image, args.run_id)))


if __name__ == "__main__":
    main()
