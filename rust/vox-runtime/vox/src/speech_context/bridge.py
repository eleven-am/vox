import asyncio
import json
import os
import sys
from pathlib import Path

from vox.core.worker_host import install_parent_death_signal, worker_parent_lost
from vox.speech_context.service import SpeechContextService
from vox.speech_context.types import speech_context_payload


async def run(protocol):
    service = SpeechContextService(timeout=8)
    try:
        await service.preload()
        print('{"ready":true}', file=protocol, flush=True)
        for line in sys.stdin:
            request = json.loads(line)
            path = Path(request["path"])
            offset = request["offset_ms"]
            result = await service.analyze_wave_path(
                path,
                timeline_offset_ms=offset,
                track_timeout=45 if request.get("recording") is True else None,
            )
            print(json.dumps(speech_context_payload(result)), file=protocol, flush=True)
    finally:
        await service.close()


if __name__ == "__main__":
    install_parent_death_signal()
    if worker_parent_lost():
        raise SystemExit(1)
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as protocol:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        asyncio.run(run(protocol))
