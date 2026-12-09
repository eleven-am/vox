import asyncio
import json
import tempfile
import unittest
import wave
from pathlib import Path

import grpc
from replay import (
    ENDPOINT_CONTROLS,
    Final,
    Result,
    Trial,
    adaptive_semantics,
    check_endpoint_controls,
    compare,
    compare_latency,
    load_adaptive_trials,
    non_silent,
    replay,
    trial_report,
    words,
)

from vox.grpc import vox_pb2 as wire
from vox.grpc.vox_pb2_grpc import (
    ConversationServiceServicer,
    ConversationServiceStub,
    add_ConversationServiceServicer_to_server,
)


class ReplayMeasurements(unittest.TestCase):
    def setUp(self):
        self.trial = Trial("es-pause", "Sí, mañana.", "es_natural_hold", 48000, 32000)

    def test_a_final_delivered_before_the_last_word_is_a_cutoff_for_both_arms(self):
        result = Result(finals=[Final(received_at=99, speech_end_ms=1300, text="Sí")])
        for arm in ("python", "rust"):
            self.assertTrue(trial_report(self.trial, 100, result, arm)["cutoff"])

    def test_a_rust_boundary_short_of_last_word_is_reported_separately(self):
        result = Result(finals=[Final(received_at=101.2, speech_end_ms=2390, text="Sí")])
        report = trial_report(self.trial, 100, result, "rust")
        self.assertFalse(report["cutoff"])
        self.assertTrue(report["suspected_cutoff"])
        self.assertTrue(report["rust_boundary_cutoff"])

    def test_padded_python_boundary_leaves_a_late_prefix_as_suspected(self):
        complete = Final(received_at=101.2, speech_end_ms=3820, text="Sí, mañana")
        fragment = Final(received_at=101.2, speech_end_ms=3820, text="Sí")
        self.assertFalse(trial_report(self.trial, 100, Result(finals=[complete]), "python")["suspected_cutoff"])
        report = trial_report(self.trial, 100, Result(finals=[fragment]), "python")
        self.assertFalse(report["cutoff"])
        self.assertTrue(report["suspected_cutoff"])
        self.assertTrue(report["wrong_final"])

    def test_correct_final_and_first_audio_share_the_last_word_clock(self):
        result = Result(
            finals=[Final(101.25, 3000, "SÍ mañana")],
            first_pcm_at=101.5,
            reply_expected=True,
        )
        report = trial_report(self.trial, 100, result, "rust")
        self.assertEqual(report["language"], "es")
        self.assertTrue(report["exact"])
        self.assertEqual(report["correct_final_ms"], 1250)
        self.assertEqual(report["first_reply_pcm_ms"], 1500)

    def test_multiple_finals_never_contribute_latency_for_correct_text(self):
        exact = Final(101.25, 3000, "Sí mañana")
        report = trial_report(self.trial, 100, Result(finals=[exact, exact]), "rust")
        self.assertTrue(report["duplicate_final"])
        self.assertIsNone(report["correct_final_ms"])

    def test_silence_is_not_first_reply_audio(self):
        self.assertFalse(non_silent(wire.ConversationAudioDelta(audio=bytes(16), sample_rate=16000)))
        self.assertTrue(non_silent(wire.ConversationAudioDelta(audio=b"\x00\x80", sample_rate=16000)))

    def test_unicode_words_keep_accents_and_internal_apostrophes(self):
        self.assertEqual(words("L’école; mañana!"), ["l'école", "mañana"])

    def test_compare_rejects_an_arm_that_did_not_finish(self):
        incomplete = [{"arm": "rust", "fixtures": "same"}] + [{"id": n} for n in range(118)]
        completed = [{"arm": "python", "fixtures": "same"}, *incomplete[1:], {"completed": 118}]
        with self.assertRaisesRegex(ValueError, "did not complete"):
            compare(completed, incomplete)

    def test_paired_latency_gate_does_not_trade_normal_reply_speed_for_fewer_cutoffs(self):
        def replay_rows(first_audio, cutoff, exact=True):
            ordinary = {
                "id": "ordinary",
                "cohort": "en_latency_normal",
                "exact": exact,
                "rust_boundary_cutoff": False,
                "correct_final_ms": 780 if exact else None,
                "first_reply_pcm_ms": first_audio,
                "missing_final": False,
                "duplicate_final": False,
            }
            hold = {
                **ordinary,
                "id": "hold",
                "cohort": "en_latency_hold",
                "cutoff_before_resume": cutoff,
                "continuation_previews": 1,
                "unrevoked_continuation_previews": int(cutoff),
            }
            return [{"fixtures": "same", "previews": True}, ordinary, hold, {"completed": 2}]

        with tempfile.TemporaryDirectory() as directory:
            baseline = Path(directory) / "baseline.log"
            candidate = Path(directory) / "candidate.log"
            baseline.write_text("".join(f"VOX_LATENCY {json.dumps(row)}\n" for row in replay_rows(1000, True)))
            for first_audio, exact, accepted in ((1001, True, False), (940, False, False), (940, True, True)):
                with self.subTest(first_audio=first_audio, exact=exact):
                    candidate.write_text(
                        "".join(f"VOX_LATENCY {json.dumps(row)}\n" for row in replay_rows(first_audio, False, exact))
                    )
                    self.assertEqual(compare_latency(baseline, candidate)["accepted"], accepted)

    def test_control_rejects_the_old_guard_even_if_both_transcripts_were_correct(self):
        complete, incomplete = ENDPOINT_CONTROLS
        observed = {
            complete: {"endpoint_verdicts": [("complete", "commit")], "correct_final_ms": 4471.0},
            incomplete: {"endpoint_verdicts": [("incomplete", "commit")], "missing_final": False},
        }
        with self.assertRaisesRegex(RuntimeError, "did not release promptly"):
            check_endpoint_controls(observed)
        observed[complete]["correct_final_ms"] = 600
        with self.assertRaisesRegex(RuntimeError, "terminal Smart Turn verdict"):
            check_endpoint_controls(observed)
        observed[incomplete].update(endpoint_verdicts=[("incomplete", "wait")], missing_final=True)
        self.assertEqual(check_endpoint_controls(observed), {complete: "commit", incomplete: "wait"})

    def test_adaptive_semantics_require_the_whole_microphone_sentence(self):
        report = trial_report(
            self.trial,
            100,
            Result(finals=[Final(101, 3000, "Sí, mañana.")]),
            "rust",
        )
        self.assertTrue(adaptive_semantics(report))
        partial = trial_report(
            self.trial,
            100,
            Result(finals=[Final(101, 3000, "Sí")]),
            "rust",
        )
        self.assertFalse(adaptive_semantics(partial))
        delayed_fragment = trial_report(
            self.trial,
            100,
            Result(finals=[Final(101, 1900, "Sí, mañana.")]),
            "rust",
        )
        self.assertTrue(delayed_fragment["exact"])
        self.assertFalse(adaptive_semantics(delayed_fragment))

    def test_adaptive_split_requires_ack_and_multilingual_sentence_sources(self):
        trials = [
            {
                "id": f"{language}-{label}",
                "expected": "Okay." if language == "en" and label == "clean" else "Sentence.",
                "cohort": f"{language}_adaptive_{label}",
                "last_word": 320,
            }
            for language in ("en", "es", "fr")
            for label in ("clean", "hold")
        ]
        identities = [
            {
                "id": row["id"],
                "group": row["id"],
                "language": row["cohort"][:2],
                "label": row["id"].split("-", 1)[1],
                "role": "ack" if row["id"] == "en-clean" else "sentence",
            }
            for row in trials
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "adaptive.jsonl").write_text("".join(json.dumps(row) + "\n" for row in trials))
            (root / "adaptive-exclusions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in identities))
            loaded, sources = load_adaptive_trials(root)
        self.assertEqual([trial.id for trial in loaded], [row["id"] for row in trials])
        self.assertEqual(set(sources), {row["id"] for row in trials})


class FixtureServer(ConversationServiceServicer):
    def __init__(self, preview_after_commit=False):
        self.preview_after_commit = preview_after_commit

    async def Converse(self, messages, context):
        request = await anext(messages)
        yield wire.ConverseServerMessage(
            session_created=wire.ConversationSessionCreated(
                turn_previews=request.session_update.turn_previews,
            )
        )
        sent = False
        async for message in messages:
            kind = message.WhichOneof("msg")
            if kind == "audio_append" and not sent:
                sent = True
                if self.preview_after_commit:
                    yield wire.ConverseServerMessage(
                        turn_eou_predicted=wire.ConversationTurnEouPredicted(action="commit", end_ms=20)
                    )
                    yield wire.ConverseServerMessage(
                        turn_preview=wire.ConversationTurnPreview(preview_id=1, transcript="Bonjour.", end_ms=20)
                    )
                yield wire.ConverseServerMessage(
                    transcript_done=wire.ConversationTranscriptDone(
                        transcript="Bonjour.",
                        end_ms=20,
                    )
                )
            elif kind == "response_start":
                yield wire.ConverseServerMessage(
                    response_created=wire.ConversationResponseCreated(
                        response_id="reply",
                        generation_id=message.response_start.generation_id,
                    )
                )
            elif kind == "response_commit":
                yield wire.ConverseServerMessage(
                    audio_delta=wire.ConversationAudioDelta(
                        response_id="reply",
                        sample_rate=16000,
                        audio=b"\x00\x80",
                    )
                )


class SharedGrpcReplay(unittest.IsolatedAsyncioTestCase):
    async def replay_recording(self, *, collect_text=False, preview_after_commit=False):
        server = grpc.aio.server()
        add_ConversationServiceServicer_to_server(FixtureServer(preview_after_commit), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        self.addAsyncCleanup(server.stop, 0)
        trial = Trial("sample", "Bonjour.", "fr_complete", 320)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with wave.open(str(root / "sample.wav"), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(bytes(640))
            async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
                return await asyncio.wait_for(
                    replay(ConversationServiceStub(channel), "rust", root, trial, tail=0.1, collect_text=collect_text),
                    timeout=3,
                )

    async def test_same_rpc_receives_session_final_and_reply_audio(self):
        measured = await self.replay_recording()
        self.assertTrue(measured["exact"])
        self.assertIsNotNone(measured["first_reply_pcm_ms"])

    async def test_preview_between_commit_and_final_is_not_precommit_evidence(self):
        measured = await self.replay_recording(collect_text=True, preview_after_commit=True)
        self.assertTrue(measured["preview_text"][0]["preceding_commit"])
