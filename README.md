# Vox

Vox is a self-hosted speech runtime for Linux with NVIDIA CUDA. It serves
Parakeet transcription, Kokoro speech synthesis, and Chatterbox Turbo voice
cloning from one Vox server. It provides OpenAI-compatible audio endpoints,
gRPC, and realtime conversations over WebRTC or WebSocket.

## Build and run

Build the image from the repository root:

```sh
docker build --platform linux/amd64 --target bundled -f rust/Dockerfile -t vox:local .
```

For a release, extract the approved commit into a fresh Linux build context
without inherited access control lists (ACLs). Set `revision` to the full
commit ID and run from the repository root.

```bash
(
  set -euo pipefail
  umask 022
  context=$(mktemp -d)
  trap 'rm -rf "$context"' EXIT
  setfacl -bk "$context"
  git archive --format=tar "${revision:?set the release commit}" | tar -xf - -C "$context"
  docker build --platform linux/amd64 --target bundled -f "$context/rust/Dockerfile" -t vox:local "$context"
  docker run --rm --network none vox:local check-bundle
)
```

In 0.1.7 an extended ACL on the Chatterbox wrapper caused BuildKit to
preserve mode `0664` despite `COPY --chmod=755`. Chatterbox could not start,
so the deployment reverted to 0.1.6. The bundled stage now checks that the
runtime user can execute each worker.

The bundled image includes the pinned models, Silero VAD, Smart Turn,
and speech-context models. For deployment, configure
`VOX_ISIS_AUDIENCE` and `VOX_ISIS_TRUSTED_PROXIES` for your ISIS proxy.
HTTP listens on 11435 and gRPC on 9090. Persist `VOX_HOME` if you store
custom voices. See the [server and API guide](docs/audio-api.md)
for the Compose example, model mounts, and credential scopes.

## Clients and migration

- [Conversation events and SDK protocol](docs/conversation-events.md)
- [Browser test client](examples/rtc-browser-client/index.html)
- [gRPC microphone check](examples/mic-echo.md)
- [Python compatibility and saved-voice migration](docs/python-compatibility.md)

Python clients and test utilities use the shared [protobuf schema](proto/vox.proto).
The generated Python bindings live under `proto/python`. When the schema
changes, regenerate them with `grpcio-tools==1.80.0`:

```sh
python -m grpc_tools.protoc -I proto \
  --python_out=proto/python/vox/grpc --pyi_out=proto/python/vox/grpc \
  --grpc_python_out=proto/python/vox/grpc proto/vox.proto
python -c 'from pathlib import Path; p = Path("proto/python/vox/grpc/vox_pb2_grpc.py"); p.write_text(p.read_text().replace("import vox_pb2 as vox__pb2", "from . import vox_pb2 as vox__pb2", 1))'
```

## Verification

The [CI workflow](.github/workflows/ci.yml) reports the required `ci-ok`
check for Vox and client changes. See the [GPU acceptance tests](docs/audio-api.md)
and [paired comparison harness](experiments/speech-cuda/vox-compare/README.md)
for isolated speech, saved-voice, and RTC checks.

Vox is licensed under [GPL-3.0-only](LICENSE). The model and runtime notices
are listed in [third-party components](rust/bundle/THIRD_PARTY.md).
