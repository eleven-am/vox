import sys
import wave
from pathlib import Path

SAMPLE_RATE = 16000
SEGMENT_SECONDS = 30


def prepare(source: Path, target: Path) -> None:
    target.mkdir()
    with wave.open(str(source), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError("recording must be mono 16 kHz PCM16")
        if audio.getnframes() < SAMPLE_RATE * SEGMENT_SECONDS:
            raise ValueError("file comparison requires at least one full segment")
        boundaries = segment_lengths(audio.getnframes())
        with (target / "clips.tsv").open("w") as manifest:
            for index, length in enumerate(boundaries, 1):
                name = f"segment-{index:04d}"
                pcm = audio.readframes(length)
                if len(pcm) != length * 2:
                    raise ValueError("recording ended before the declared sample count")
                with wave.open(str(target / f"{name}.wav"), "wb") as clip:
                    clip.setparams(audio.getparams())
                    clip.setnframes(length)
                    clip.writeframes(pcm)
                manifest.write(f"{name}\tprivate\t\n")
    (target / "final-passes").write_text("5\n")


def segment_lengths(samples: int) -> list[int]:
    segment_samples = SAMPLE_RATE * SEGMENT_SECONDS
    complete, remainder = divmod(samples, segment_samples)
    lengths = [segment_samples] * complete
    if 0 < remainder < SAMPLE_RATE and lengths:
        lengths[-1] += remainder
    elif remainder:
        lengths.append(remainder)
    return lengths


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
