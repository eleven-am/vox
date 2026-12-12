import struct
import unittest
from unittest.mock import Mock, mock_open

from contract import differences, model_names, readable_recording_payload, wav_observation


class ContractTest(unittest.TestCase):
    def test_streamed_wav_preserves_its_observable_format(self):
        prefix = (
            b"RIFF" + b"\xff" * 4 + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 1, 1, 24000, 48000, 2, 16)
            + b"data" + b"\xff" * 4
        )
        self.assertEqual(wav_observation(prefix + b"\x80\x00"), {
            "encoding": 1,
            "channels": 1,
            "sample_rate": 24000,
            "bits": 16,
            "unknown_riff_size": True,
            "unknown_data_size": True,
        })
        with self.assertRaisesRegex(ValueError, "no audible samples"):
            wav_observation(prefix + b"\x00\x00")

    def test_comparison_does_not_ignore_missing_fields_or_changed_defaults(self):
        python = {"http": {"speech": {"rate": 24000, "format": "wav"}}}
        rust = {"http": {"speech": {"rate": 16000, "final": True}}}
        self.assertEqual(list(differences(python, rust)), [
            "http.speech.final", "http.speech.format", "http.speech.rate",
        ])

    def test_catalog_requires_both_observed_models(self):
        with self.assertRaisesRegex(ValueError, "parakeet-stt"):
            model_names(["kokoro-tts:v1.0"], str)

    def test_recording_uses_readable_multipart_defaults_without_publishing_audio(self):
        fixture = Mock(name="fixture")
        fixture.name = "public.wav"
        fixture.open = mock_open(read_data=b"audio-content")
        payload = readable_recording_payload(fixture, "fixture-boundary")
        self.assertIn(b'filename="public.wav"\r\n', payload)
        self.assertIn(b'name="speech_context"\r\n\r\nfalse', payload)
        self.assertIn(b'name="temperature"\r\n\r\n0', payload)
        self.assertTrue(payload.endswith(b"\r\n--fixture-boundary--\r\n"))
