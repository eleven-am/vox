import json
import os
import sys
from dataclasses import asdict
from importlib.util import find_spec

from vox.core.ner import LANG_MODELS, annotate, preload_model
from vox.core.worker_host import install_parent_death_signal, worker_parent_lost


def run(protocol):
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    if find_spec(LANG_MODELS["en"]) is None or not preload_model():
        raise RuntimeError("The staged English annotation model is unavailable")
    print('{"ready":true}', file=protocol, flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        entities, topics = annotate(request["text"], request["language"] or "en")
        result = {"entities": [asdict(entity) for entity in entities], "topics": topics}
        print(json.dumps(result, ensure_ascii=False), file=protocol, flush=True)


if __name__ == "__main__":
    install_parent_death_signal()
    if worker_parent_lost():
        raise SystemExit(1)
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as protocol:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        run(protocol)
