import json
import subprocess
import sys
import unittest
from pathlib import Path

from job import (
    GPU,
    PYTHON_IMAGE,
    adaptive_job,
    adaptive_locked_job,
    assets_claim,
    bundled_job,
    isolated_job,
    preflight_job,
    python_runtime_job,
    replay_job,
    wire_contract_job,
)


class CompareJobTest(unittest.TestCase):
    build = "ghcr.io/eleven-am/speech-cuda-probes@sha256:" + "a" * 64
    run_id = "abc123"

    def test_inference_pods_request_nvidia_runtime_and_one_gpu(self):
        manifests = [
            preflight_job(self.build, self.run_id),
            replay_job("python", self.build, self.run_id, self.run_id),
            replay_job("rust", self.build, self.run_id),
        ]
        for manifest in manifests:
            pod = manifest["spec"]["template"]["spec"]
            with self.subTest(job=manifest["metadata"]["name"]):
                self.assertEqual(pod["runtimeClassName"], "nvidia")
                self.assertFalse(pod["automountServiceAccountToken"])
                self.assertEqual(
                    sum(container["resources"]["limits"].get(GPU, 0) for container in pod["containers"]),
                    1,
                )

    def test_preflight_exercises_the_rust_replay_copy(self):
        preflight = preflight_job(self.build, self.run_id)["spec"]["template"]["spec"]
        replay = replay_job("rust", self.build, self.run_id)["spec"]["template"]["spec"]
        self.assertEqual(preflight["initContainers"][-1], replay["initContainers"][0])
        self.assertTrue(replay["initContainers"][0]["volumeMounts"][-1]["readOnly"])
        self.assertIn("--no-preserve=mode,ownership", replay["initContainers"][0]["args"][0])

    def test_wire_jobs_compare_one_staged_recording_on_the_exact_server_images(self):
        candidate = self.build[:-64] + "b" * 64
        baseline = wire_contract_job("python", self.build, self.run_id, runtime_id=self.run_id)
        rust = wire_contract_job("rust", self.build, self.run_id, compatibility_image=candidate)
        baseline_pod, rust_pod = (job["spec"]["template"]["spec"] for job in (baseline, rust))
        self.assertEqual(baseline_pod["initContainers"][0], rust_pod["initContainers"][0])
        stage = rust_pod["initContainers"][0]
        self.assertIn("/staged/parakeet/source.wav", stage["args"][0])
        self.assertNotIn("/staged/kokoro", stage["args"][0])
        self.assertTrue(stage["volumeMounts"][-1]["readOnly"])
        python_server, python_client = baseline_pod["containers"]
        rust_server, rust_client = rust_pod["containers"]
        self.assertEqual(python_server["image"], PYTHON_IMAGE)
        self.assertEqual(rust_server["image"], candidate)
        self.assertEqual(rust_server["command"][-1], "compatibility")
        self.assertEqual(python_client["args"], ["wire-contract", "python"])
        self.assertEqual(rust_client["args"], ["wire-contract", "rust"])
        self.assertEqual(python_client | {"args": rust_client["args"]}, rust_client)
        for job, pod in ((baseline, baseline_pod), (rust, rust_pod)):
            self.assertTrue(job["metadata"]["name"].startswith("vox-compare-wire-"))
            self.assertEqual(pod["runtimeClassName"], "nvidia")
            self.assertFalse(pod["automountServiceAccountToken"])
            self.assertEqual([container["resources"]["limits"].get(GPU, 0) for container in pod["containers"]], [1, 0])

    def test_wire_cli_requires_the_correct_digest_pinned_arm_inputs(self):
        script = str(Path(__file__).with_name("job.py"))
        python = [sys.executable, "-B", script, "wire-python", self.build, self.run_id]
        rust = [sys.executable, "-B", script, "wire-rust", self.build, self.run_id]
        candidate = self.build[:-64] + "b" * 64
        for command, option, argument, fail in (
            (python, "--python-runtime-id", self.run_id, "run the isolated python-runtime preflight"),
            (rust, "--compatibility-image", candidate, "provide the Rust compatibility image by digest"),
        ):
            rejected = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(rejected.returncode, 2, rejected.stderr)
            self.assertIn(fail, rejected.stderr)
            accepted = subprocess.run(command + [option, argument], capture_output=True, text=True, check=True)
            pod = json.loads(accepted.stdout)["spec"]["template"]["spec"]
            self.assertEqual(pod["containers"][1]["args"], ["wire-contract", command[3].removeprefix("wire-")])

    def test_bundled_server_uses_its_own_image_and_ephemeral_synthetic_voice(self):
        client = self.build[:-64] + "b" * 64
        job = bundled_job(self.build, client, self.run_id)
        pod = job["spec"]["template"]["spec"]
        fixtures, reference = pod["initContainers"]
        server, replay = pod["containers"]
        self.assertEqual(pod["runtimeClassName"], "nvidia")
        self.assertFalse(pod["automountServiceAccountToken"])
        self.assertEqual(fixtures["image"], client)
        self.assertIn("check-fixtures", fixtures["command"])
        self.assertEqual(reference["image"], self.build)
        self.assertEqual(reference["command"][0], "espeak-ng")
        self.assertEqual(server["image"], self.build)
        self.assertEqual(server["resources"]["limits"][GPU], 1)
        self.assertEqual(replay["image"], client)
        self.assertFalse(any("persistentVolumeClaim" in volume for volume in pod["volumes"]))

    def test_adaptive_job_stages_a_separate_fresh_split_and_reuses_the_bundled_server(self):
        client = self.build[:-64] + "b" * 64
        job = adaptive_job(self.build, client, self.run_id)
        pod = job["spec"]["template"]["spec"]
        fixtures, reference = pod["initContainers"]
        server, replay = pod["containers"]
        self.assertEqual(job["metadata"]["name"], f"vox-compare-adaptive-{self.run_id}")
        self.assertEqual(fixtures["command"], ["/bin/bash", "-ec"])
        self.assertIn("--holdout --fresh", fixtures["args"][0])
        subprocess.run(["bash", "-n", "-c", fixtures["args"][0]], check=True)
        self.assertEqual(reference["command"][0], "espeak-ng")
        self.assertEqual(server["image"], self.build)
        self.assertIn("replay.py adaptive /assets/replay", replay["command"][-1])
        self.assertIn(
            {"key": "transcript.py", "path": "transcript.py"},
            next(volume for volume in pod["volumes"] if volume["name"] == "harness")["configMap"]["items"],
        )
        self.assertEqual(
            pod["volumes"][-1]["configMap"]["name"],
            f"vox-compare-adaptive-{self.run_id}",
        )
        self.assertIn(
            {"key": "fixtures.json", "path": "turn-replay/fixtures.json"},
            pod["volumes"][-1]["configMap"]["items"],
        )

        locked = adaptive_locked_job(self.build, client, self.run_id)
        locked_pod = locked["spec"]["template"]["spec"]
        self.assertNotIn("args", locked_pod["initContainers"][0])
        self.assertIn("replay.py adaptive-locked /assets/replay", locked_pod["containers"][1]["command"][-1])

    def test_latency_replay_stages_the_same_blind_selection_on_either_image(self):
        client = self.build[:-64] + "b" * 64
        job = isolated_job("latency", self.build, client, self.run_id)
        pod = job["spec"]["template"]["spec"]
        command = pod["initContainers"][0]["args"][0]
        subprocess.run(["bash", "-n", "-c", command], check=True)
        self.assertIn("--latency-exclude /assets/replay/calibration/calibration-fit.jsonl", command)
        self.assertIn("--latency-exclude /assets/replay/calibration/calibration-validation.jsonl", command)
        self.assertIn("replay.py latency /assets/replay", pod["containers"][1]["command"][-1])

    def test_python_runtime_archive_stages_without_a_gpu_and_is_read_only_to_the_replay(self):
        staging = python_runtime_job(self.run_id)["spec"]["template"]["spec"]
        replay = replay_job("python", self.build, self.run_id, self.run_id)["spec"]["template"]["spec"]
        self.assertNotIn(GPU, staging["containers"][0]["resources"]["limits"])
        self.assertEqual(staging["volumes"][0]["name"], "assets")
        self.assertIn("emptyDir", staging["volumes"][0])
        self.assertEqual(
            staging["volumes"][1]["persistentVolumeClaim"]["claimName"],
            assets_claim(self.run_id)["metadata"]["name"],
        )
        self.assertTrue(replay["initContainers"][1]["volumeMounts"][1]["readOnly"])
        for script in (staging["containers"][0]["args"][0], replay["initContainers"][1]["args"][0]):
            subprocess.run(["bash", "-n", "-c", script], check=True)
