import subprocess
import unittest

from job import GPU, assets_claim, preflight_job, python_runtime_job, replay_job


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
                    sum(container["resources"]["limits"].get(GPU, 0) for container in pod["containers"]), 1,
                )

    def test_preflight_exercises_the_rust_replay_copy(self):
        preflight = preflight_job(self.build, self.run_id)["spec"]["template"]["spec"]
        replay = replay_job("rust", self.build, self.run_id)["spec"]["template"]["spec"]
        self.assertEqual(preflight["initContainers"][-1], replay["initContainers"][0])
        self.assertTrue(replay["initContainers"][0]["volumeMounts"][-1]["readOnly"])
        self.assertIn("--no-preserve=mode,ownership", replay["initContainers"][0]["args"][0])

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
