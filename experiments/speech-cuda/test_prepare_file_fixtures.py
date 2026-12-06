import importlib.util
import tempfile
import unittest
import wave
from pathlib import Path

source = Path(__file__).with_name("prepare-file-fixtures.py")
spec = importlib.util.spec_from_file_location("prepare_file_fixtures", source)
prepare_file = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_file)


class PrepareFileFixtures(unittest.TestCase):
    def test_prepares_every_sample_without_copying_source_name_into_manifest(self):
        pcm = b"\x00\x01" * (30 * 16000) + b"\x02\x03" * (2 * 16000)
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            source_audio = directory / "private-name.wav"
            with wave.open(str(source_audio), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(pcm)
            target = directory / "segments"
            prepare_file.prepare(source_audio, target)
            self.assertEqual(
                (target / "clips.tsv").read_text(),
                "segment-0001\tprivate\t\nsegment-0002\tprivate\t\n",
            )
            samples = []
            for path in sorted(target.glob("*.wav")):
                with wave.open(str(path), "rb") as audio:
                    samples.append(audio.readframes(audio.getnframes()))
            self.assertEqual(b"".join(samples), pcm)

    def test_subsecond_tail_is_kept_without_triggering_nemo_padding(self):
        self.assertEqual(prepare_file.segment_lengths(30 * 16000 + 100), [30 * 16000 + 100])
