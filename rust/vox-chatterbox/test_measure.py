import unittest

from measure import CASES, STAGES, summarize, verify_placement


class ProbeEvidence(unittest.TestCase):
    def test_graph_placement_preserves_cpu_and_cuda_counts(self):
        log = "\n".join(
            f"placement {stage}  All nodes placed on [{('CPU' if stage == 'token_embedder' else 'CUDA')}ExecutionProvider]. Number of nodes: 100"
            for stage in STAGES
        ) + "\nplacement language_model  Node(s) placed on [CPUExecutionProvider]. Number of nodes: 7"
        observed = verify_placement(log)
        self.assertEqual(observed["language_model"], {"CUDAExecutionProvider": 100, "CPUExecutionProvider": 7})
        with self.assertRaisesRegex(ValueError, "no CUDA nodes"):
            verify_placement(log.replace("language_model  All nodes placed on [CUDA", "language_model  All nodes placed on [CPU"))

    def test_timing_summary_rejects_missing_or_duplicate_runs(self):
        rows = [{"model_load_ms": 100}, {"case": "short", "cold": True, "run": 0, "first_audio_ms": 20}]
        rows += [
            {"case": case, "cold": False, "run": run, "first_audio_ms": run, "complete_ms": 2 * run}
            for case in CASES for run in range(1, 11)
        ]
        result = summarize("test", rows)
        self.assertEqual(result["load_then_first_audio_ms"], 120)
        self.assertEqual(result["warm"]["short"]["first_audio_ms"], {"median": 5.5, "max": 10})
        with self.assertRaisesRegex(ValueError, "missing or duplicate"):
            summarize("test", rows[:-1])


if __name__ == "__main__":
    unittest.main()
