import io
import json
import unittest
import wave
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

spec = spec_from_file_location("rust_turn_fixtures", Path(__file__).with_name("rust-turn-fixtures.py"))
fixtures = module_from_spec(spec)
spec.loader.exec_module(fixtures)


def wav_row(samples, subtype):
    audio = io.BytesIO()
    sf.write(audio, samples, fixtures.RATE, format="WAV", subtype=subtype)
    return {"id": "fixture", "audio": {"bytes": audio.getvalue()}}


class SpeechFixturesTest(unittest.TestCase):
    def test_float_wav_scales_to_pcm_and_clips_at_the_integer_bounds(self):
        samples = np.array([-1.25, -0.5, 0.0, 0.25, 1.0, 1.25], dtype=np.float32)
        row = wav_row(samples, "FLOAT")
        expected = np.array([-32768, -16384, 0, 8192, 32767, 32767], dtype=np.int16)
        np.testing.assert_array_equal(fixtures.natural_pcm(row), expected)

    def test_pcm16_wav_samples_are_preserved(self):
        pcm = np.array([-32768, -1234, -1, 0, 1, 6789, 32767], dtype=np.int16)
        np.testing.assert_array_equal(fixtures.natural_pcm(wav_row(pcm, "PCM_16")), pcm)

    def test_float_wav_with_nonfinite_audio_is_rejected(self):
        row = wav_row(np.array([0.0, np.nan, 0.25], dtype=np.float32), "FLOAT")
        with self.assertRaisesRegex(ValueError, "non-finite audio: fixture"):
            fixtures.natural_pcm(row)

    def test_staging_rejects_near_silence_in_the_retained_speech(self):
        samples = np.tile(np.array([0, -1, 1], dtype=np.int16), 320)
        samples[-32:] = 16000
        manifest = io.StringIO()
        with TemporaryDirectory() as work:
            target = Path(work)
            with self.assertRaisesRegex(ValueError, "missing speech: quiet"):
                fixtures.save(target, manifest, "quiet", "short_reply", samples, len(samples) - 32, "Yes")
            self.assertFalse((target / "quiet.wav").exists())
        self.assertEqual(manifest.getvalue(), "")

    def test_staging_preserves_speech_and_leading_silence(self):
        pcm = np.array([-32768, 0, 1234, 16384], dtype=np.int16)
        manifest = io.StringIO()
        with TemporaryDirectory() as work:
            target = Path(work)
            fixtures.save(target, manifest, "reply", "short_reply", pcm, 3, "Yes")
            with wave.open(str(target / "reply.wav"), "rb") as wav:
                staged = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        np.testing.assert_array_equal(staged[:fixtures.LEADING_SAMPLES], 0)
        np.testing.assert_array_equal(staged[fixtures.LEADING_SAMPLES:], pcm[:3])
        self.assertEqual(json.loads(manifest.getvalue())["last_word"], len(staged))


if __name__ == "__main__":
    unittest.main()
