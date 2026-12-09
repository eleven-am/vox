import json
import math
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from fit_endpoint import (
    Evidence,
    FlashTurn,
    Model,
    Pause,
    TextPolicy,
    attach_preview_scores,
    calibrate,
    clips_are_disjoint,
    earliest_release,
    f32,
    fit,
    labeled_pauses,
    load_evidence,
    load_exclusions,
    load_preview_evidence,
    release_with_text,
    rust_source,
    select_latency_policy,
    training_loss,
)


def trace_pause(end, score, label, cursor, seen):
    return {
        "speech_end_sample": end,
        "score": {"probability": score},
        "score_seen": None if seen is None else {"cursor": end + seen, "confirmed_silence": seen},
        "outcome": {label: {"cursor": cursor, "confirmed_silence": cursor - end - 512}},
        "prior_resumes": 0,
        "prior_pause_samples": 0,
        "voiced_samples": 32_000,
    }


def example():
    return {
        "id": "trial",
        "group": "recording",
        "last_word_sample": 39_000,
        "resume_sample": 22_000,
        "pauses": [
            trace_pause(12_000, 0.9, "resumed", 22_000, 1_000),
            trace_pause(39_300, 0.8, "eof", 100_000, 1_000),
        ],
    }


def examples():
    return tuple(
        Pause(
            f"resume-{index}",
            0.1 + 0.015 * index,
            index % 3,
            300 * index,
            32_000,
            7_000,
            10_000 + 900 * index,
            10_000 + 900 * index,
        )
        for index in range(24)
    ) + tuple(
        Pause(f"final-{index}", 0.95 - 0.008 * index, index % 2, 32 * index, 36_000, 5_000, 80_000, None)
        for index in range(30)
    )


class EvidenceTests(unittest.TestCase):
    def test_preview_scores_require_the_same_pause_and_arrival_before_resumption(self):
        trial = example()
        pauses = tuple(labeled_pauses(trial))
        evidence = Evidence({"trial": "recording"}, "a" * 64, pauses, 0)
        row = {
            "last_word_sample": 39_000,
            "previews": [
                {"end_ms": 749, "received_ms": -1500, "text": "wrong pause", "preceding_commit": False},
                {"end_ms": 750, "received_ms": -1000, "text": "opening preview", "preceding_commit": False},
                {"end_ms": 2456, "received_ms": 740, "text": "final preview", "preceding_commit": False},
            ],
        }
        with patch("fit_endpoint.FlashTurn.score", autospec=True, return_value=0.8) as score:
            scorer = FlashTurn.__new__(FlashTurn)
            collected, _ = attach_preview_scores(evidence, {"trial": row}, scorer)
        self.assertIsNone(collected[0].text_score)
        self.assertEqual(collected[1].entry, 1_000)
        self.assertEqual(collected[1].text_entry, 11_540)
        self.assertEqual(collected[1].text_score, 0.8)
        score.assert_called_once_with(scorer, "final preview")

    def test_preview_after_a_committed_turn_cannot_score_the_original_pause(self):
        trial = example()
        evidence = Evidence({"trial": "recording"}, "a" * 64, tuple(labeled_pauses(trial)), 0)
        row = {
            "last_word_sample": 39_000,
            "previews": [{"end_ms": 2456, "received_ms": 740, "text": "suffix", "preceding_commit": True}],
        }
        with patch("fit_endpoint.FlashTurn.score", autospec=True) as score:
            collected, _ = attach_preview_scores(evidence, {"trial": row}, FlashTurn.__new__(FlashTurn))
        self.assertEqual(tuple(collected), evidence.pauses)
        score.assert_not_called()

    def test_preview_with_different_pcm_is_rejected(self):
        trial = example()
        evidence = Evidence({"trial": "recording"}, "a" * 64, tuple(labeled_pauses(trial)), 0, {"trial": "b" * 64})
        row = {"last_word_sample": 39_000, "pcm_sha256": "c" * 64, "previews": []}
        with self.assertRaisesRegex(ValueError, "text and acoustic PCM differ"):
            attach_preview_scores(evidence, {"trial": row}, FlashTurn.__new__(FlashTurn))

    def test_missing_pcm_hashes_on_both_sides_do_not_verify_a_trial(self):
        trial = example()
        evidence = Evidence(
            {"trial": "recording", "another": "different"}, "a" * 64, tuple(labeled_pauses(trial)), 0,
            {"another": "b" * 64},
        )
        with self.assertRaisesRegex(ValueError, "missing or invalid native PCM fingerprint"):
            attach_preview_scores(
                evidence, {"trial": {"last_word_sample": 39_000, "previews": []}}, FlashTurn.__new__(FlashTurn)
            )

    def test_late_text_cannot_prevent_a_release_already_allowed_by_audio(self):
        baseline = Model((0.0, 0.0, 0.0, 0.0, 0.0), 0.0, 0.0)
        policy = TextPolicy(baseline, 0.0, 2.0)
        hold = Pause("recording", 0.5, 0, 0, 10_000, 1_000, 20_000, 21_000, text_score=0, text_entry=18_000)
        baseline_release = earliest_release(baseline, hold, 0.4)
        self.assertIsNotNone(baseline_release)
        self.assertLess(baseline_release, hold.text_entry)
        self.assertEqual(release_with_text(hold, baseline, 0.4, policy, 0), baseline_release)

    @unittest.skipUnless(os.environ.get("VOX_TEXT_ENDPOINT_TEST_MODEL"), "requires pinned model assets")
    def test_pinned_flash_turn_outputs_calibratable_completion_scores_on_cpu(self):
        classifier = FlashTurn(Path(os.environ["VOX_TEXT_ENDPOINT_TEST_MODEL"]))
        unfinished = classifier.score("If I go there tomorrow then")
        finished = classifier.score("What time are we leaving?")
        self.assertGreater(finished, unfinished)
        self.assertTrue(0 < unfinished < finished < 1)

    def test_preview_collection_cannot_consume_the_holdout_or_an_unfinished_partition(self):
        start = {"split": "fit", "fixtures": "group", "previews": True}
        complete = {"split": "fit", "completed": 1}
        rows = [start, {"id": "trial", "previews": []}, complete]
        rows.extend({"split": "holdout", **{k: v for k, v in row.items() if k != "split"}} for row in rows[:3])
        payload = "".join(f"VOX_TEXT {json.dumps(row)}\n" for row in rows)
        with (
            patch.object(Path, "read_text", return_value=payload),
            self.assertRaisesRegex(ValueError, "fit and validation splits only"),
        ):
            load_preview_evidence(Path("text.log"))

    def test_reads_only_complete_observe_only_replay(self):
        trial = example()
        case = f"case={json.dumps(trial)}"
        summary = {"arm": "collect", "count": 1, "fingerprint": "2" * 64}
        log = f"{case}\nsummary={json.dumps(summary)}\n"
        with patch.object(Path, "read_text", return_value=log):
            evidence = load_evidence(Path("fixture.log"))
        self.assertEqual(evidence.identities, {"trial": "recording"})
        self.assertEqual([pause.resumed_at for pause in evidence.pauses], [10_000, None])
        self.assertEqual(evidence.pauses[0].horizon, 9_488)
        with (
            patch.object(Path, "read_text", return_value=case),
            self.assertRaisesRegex(ValueError, "missing or incomplete"),
        ):
            load_evidence(Path("fixture.log"))

    def test_runtime_commit_is_not_ground_truth(self):
        trial = example()
        trial["pauses"][0]["outcome"] = {"committed": {"cursor": 18_000}}
        with self.assertRaisesRegex(ValueError, "decision, not an observed pause outcome"):
            list(labeled_pauses(trial))

    def test_a_completed_end_can_follow_the_last_word_on_the_vad_clock(self):
        pauses = list(labeled_pauses(example()))
        self.assertEqual(len(pauses), 2)
        self.assertIsNone(pauses[1].resumed_at)

    def test_does_not_infer_safety_if_annotated_resumption_was_never_observed(self):
        trial = example()
        trial["pauses"].pop(0)
        with self.assertRaisesRegex(ValueError, "labeled mid-turn resumption was not observed"):
            list(labeled_pauses(trial))

    def test_collection_counts_unseen_labels_without_inventing_resumption_events(self):
        trial = example()
        trial.pop("resume_sample")
        trial["resume_samples"] = [5_000, 22_000]
        summary = {"arm": "collect", "count": 1, "fingerprint": "2" * 64}
        log = f"case={json.dumps(trial)}\nsummary={json.dumps(summary)}\n"
        with patch.object(Path, "read_text", return_value=log):
            evidence = load_evidence(Path("fixture.log"))
        self.assertEqual(evidence.unmatched_annotated_resumptions, 1)
        self.assertEqual([pause.resumed_at for pause in evidence.pauses], [10_000, None])

    def test_resumption_before_the_score_is_visible_is_not_a_calibration_opportunity(self):
        trial = example()
        trial["pauses"][0]["score_seen"] = None
        self.assertEqual([pause.resumed_at for pause in labeled_pauses(trial)], [None])
        trial["pauses"][0]["score_seen"] = {"cursor": 21_800, "confirmed_silence": 9_800}
        self.assertEqual([pause.resumed_at for pause in labeled_pauses(trial)], [None])

    def test_distinct_clips_of_one_recording_cannot_cross_partitions(self):
        with self.assertRaisesRegex(ValueError, "group recording crosses training and holdout"):
            clips_are_disjoint({"training": {"clip-a": "recording"}, "holdout": {"clip-b": "recording"}})
        clips_are_disjoint({"training": {"a": "group", "b": "group"}, "holdout": {"c": "other"}})

    def test_locked_manifest_expands_grouped_recording_identities(self):
        manifest = {"group": "conversation", "recordings": ["opening", "continuation"]}
        with patch.object(Path, "read_text", return_value=json.dumps(manifest)):
            self.assertEqual(
                load_exclusions(Path("locked.jsonl")),
                {"opening": "conversation", "continuation": "conversation"},
            )


class FitTests(unittest.TestCase):
    def test_latency_gate_rejects_protection_that_slows_normal_replies(self):
        baseline = Model((0.3, 0.0, 0.0, 0.0, 0.0), 0.3, 0.4)
        normal = Pause("end", 0.98, 0, 0, 24_000, 6_400, 80_000, None)
        hold = Pause("hold", 0.01, 0, 0, 24_000, 6_400, 36_000, 37_000, True)
        threshold = f32(baseline.risk(normal, 24_000))
        chosen, report = select_latency_policy(baseline, threshold, baseline, [normal, hold])
        self.assertIsNone(chosen)
        self.assertFalse(report["accepted"])
        self.assertEqual(report["baseline_cutoffs"], 1)

    def test_latency_gate_selects_separation_without_waiting_longer(self):
        baseline = Model((0.3, 0.0, 0.0, 0.0, 0.0), 0.3, 0.4)
        fitted = Model((0.3, -4.0, 0.0, 0.0, 0.0), 0.3, 0.4)
        normal = Pause("end", 0.98, 0, 0, 24_000, 6_400, 80_000, None)
        hold = Pause("hold", 0.01, 0, 0, 24_000, 6_400, 36_000, 37_000, True)
        threshold = f32(baseline.risk(normal, 24_000))
        chosen, report = select_latency_policy(baseline, threshold, fitted, [normal, hold])
        self.assertEqual(chosen[0], fitted)
        self.assertEqual(report["candidate_cutoffs"], 0)
        self.assertLessEqual(
            report["candidate_last_word_to_eligible_samples"]["p90"],
            report["baseline_last_word_to_eligible_samples"]["p90"],
        )

    def test_joint_likelihood_gradient_matches_finite_differences(self):
        pauses = examples()
        weights = [0.2, -0.3, 0.1, 0.4, -0.1, 0.3, 0.1]
        _, gradient = training_loss(weights, pauses)
        for index, derivative in enumerate(gradient):
            with self.subTest(parameter=index):
                left, right = weights.copy(), weights.copy()
                left[index] -= 1e-5
                right[index] += 1e-5
                estimated = (training_loss(right, pauses)[0] - training_loss(left, pauses)[0]) / 2e-5
                self.assertAlmostEqual(estimated, derivative, places=6)

    def test_fit_retains_the_final_mass_and_uses_score_and_pause_history(self):
        model = fit(examples())
        self.assertLess(model.prior[1], 0)
        self.assertTrue(all(weight != 0.0 for weight in model.prior))
        resume, final = examples()[0], examples()[-1]
        self.assertLess(model.risk(final, 0), model.risk(resume, 0))
        self.assertGreater(model.risk(resume, 0), model.risk(resume, 20_000))
        self.assertGreater(model.risk(resume, 20_000), model.risk(resume, 50_000))
        self.assertGreater(model.risk(resume, 50_000), 0.0)

    def test_release_is_never_predicted_before_the_score_is_published_or_after_eof(self):
        model = Model((0.3, -1.0, 0.0, 0.0, 0.0), 0.3, 0.4)
        final = Pause("final", 0.9, 0, 0, 9_000, 1_600, 80_000, None)
        self.assertEqual(earliest_release(model, final, 0.9), final.entry)
        self.assertIsNone(earliest_release(model, final, 0.0))
        at_sample = f32(model.risk(final, 25_000))
        self.assertEqual(earliest_release(model, final, at_sample), 25_000)

    def test_calibration_protects_the_worst_continuation_and_counts_recording_groups(self):
        model = Model((0.3, -1.0, 0.0, 0.0, 0.0), 0.3, 0.4)
        pauses = (
            Pause("one", 0.3, 0, 0, 7_200, 1_600, 5_500, 6_012),
            Pause("one", 0.9, 0, 0, 9_000, 1_600, 6_000, 6_512),
            Pause("two", 0.7, 0, 0, 9_000, 1_600, 26_000, 26_512),
            Pause("three", 0.9, 0, 0, 24_000, 1_600, 80_000, None),
        )
        report = calibrate(model, pauses)
        self.assertEqual(report["scored_resume_groups"], 2)
        self.assertEqual(report["scored_resumes"], 3)
        self.assertAlmostEqual(report["future_eligible_continuation_group_cutoff_upper_bound"], 1 - math.sqrt(0.05))
        for pause in pauses[:-1]:
            self.assertLess(report["max_resume_risk"], f32(model.risk(pause, pause.horizon)))
        result = rust_source(model, report["max_resume_risk"])
        self.assertIn("pub(crate) const MAX_RESUME_RISK: f32", result)
        self.assertIn("pub(crate) fn risk(", result)


if __name__ == "__main__":
    unittest.main()
