import csv
import io
import subprocess
import sys
import tarfile
from pathlib import Path


def render(text: str, voice: str) -> bytes:
    raw = subprocess.check_output(["espeak-ng", "--stdout", "-v", voice, "-s", "155", text])
    return subprocess.check_output(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "wav", "-i", "pipe:0",
            "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1",
        ],
        input=raw,
    )


def add(archive: tarfile.TarFile, name: str, payload: bytes):
    entry = tarfile.TarInfo(name)
    entry.size = len(payload)
    archive.addfile(entry, io.BytesIO(payload))


def main(source: Path):
    with source.open() as manifest:
        cases = list(csv.reader(manifest, delimiter="\t"))
    entries = []
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as archive:
        for voice in ("en-us", "en-gb", "en-gb-scotland"):
            for name, target, label, reference in cases:
                clip_id = f"{voice}-{name}"
                add(archive, f"{clip_id}.wav", render(reference, voice))
                entries.append(f"{clip_id}\t{target}\t{label}\n")
        add(archive, "cases.tsv", "".join(entries).encode())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
