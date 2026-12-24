FROM rust:1.99-bookworm@sha256:e6f2cff35d0f309acf8433b4f05878ed77092602c5065cc81801177da0bb3a9c AS build
ARG SHERPA_ARCHIVE=sherpa-onnx-v2.0.3-cuda-12.x-cudnn-9.x-onnxruntime1.28.2-linux-x64-gpu.tar.bz2
ARG SHERPA_SHA256=240afaa2788151d03be43da257c90c95400f298b8bc81e6934534cb97a25b483
ENV SHERPA_ONNX_LIB_DIR=/opt/sherpa/lib
ENV LD_LIBRARY_PATH=/opt/sherpa/lib
ENV ORT_LIB_PATH=/opt/sherpa/lib ORT_PREFER_DYNAMIC_LINK=1 ORT_SKIP_DOWNLOAD=1
ENV CARGO_BUILD_JOBS=4

RUN apt-get update && apt-get install -y --no-install-recommends bzip2 cmake curl ca-certificates libprotobuf-dev libssl-dev pkg-config protobuf-compiler
RUN mkdir -p /opt/sherpa && \
    curl --fail --silent --show-error --location --retry 3 \
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/${SHERPA_ARCHIVE}" \
        --output /tmp/sherpa.tar.bz2 && \
    printf '%s  %s\n' "$SHERPA_SHA256" /tmp/sherpa.tar.bz2 | sha256sum -c - && \
    tar -xjf /tmp/sherpa.tar.bz2 -C /opt/sherpa --strip-components=1 && \
    test -f /opt/sherpa/lib/libonnxruntime_providers_cuda.so

WORKDIR /work/rust
COPY rust/ ./
COPY proto/vox.proto /work/proto/vox.proto
COPY src/vox/streaming/assets/silero_vad.onnx /work/src/vox/streaming/assets/silero_vad.onnx
RUN rustup component add rustfmt && cargo fmt --all --check && \
    cargo build --workspace --release --locked && cargo test --workspace --release --no-run --locked

FROM rust:1.99-bookworm@sha256:e6f2cff35d0f309acf8433b4f05878ed77092602c5065cc81801177da0bb3a9c AS chatterbox-build
ENV ORT_SKIP_DOWNLOAD=1 CARGO_BUILD_JOBS=4
WORKDIR /work
RUN apt-get update && apt-get install -y --no-install-recommends pkg-config libssl-dev ca-certificates ffmpeg
COPY rust/vox-runtime /work/rust/vox-runtime
COPY rust/vox-tts /work/rust/vox-tts
COPY rust/vox-chatterbox /work/rust/vox-chatterbox
WORKDIR /work/rust/vox-chatterbox
RUN rustup component add rustfmt && cargo fmt --check && \
    cargo test --release --locked --no-default-features --bin vox-chatterbox-cuda-worker && \
    cargo test --release --locked --no-default-features --bin vox-chatterbox-cuda-worker -- --ignored && \
    cargo build --release --locked --no-default-features --bin vox-chatterbox-cuda-worker

FROM debian:bookworm-slim AS chatterbox-runtime
WORKDIR /work
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl
COPY rust/vox-chatterbox/runtime.sh .
RUN bash runtime.sh && \
    mkdir -p /runtime/ort /runtime/cudnn /licenses && \
    cp -P /opt/ort/lib/libonnxruntime.so* /opt/ort/lib/libonnxruntime_providers_shared.so /opt/ort/lib/libonnxruntime_providers_cuda.so /runtime/ort/ && \
    cp -P /opt/cudnn/libcudnn*.so.9* /runtime/cudnn/ && \
    cp /opt/cudnn/COPYRIGHT /licenses/Chatterbox-cuDNN-Copyright.txt && \
    cp /opt/ort/LICENSE /licenses/Chatterbox-ONNX-Runtime-MIT.txt && \
    cp /opt/ort/ThirdPartyNotices.txt /licenses/Chatterbox-ONNX-Runtime-ThirdPartyNotices.txt

FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04 AS test
ENV SHERPA_ONNX_LIB_DIR=/opt/sherpa/lib
ENV LD_LIBRARY_PATH=/opt/sherpa/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
ENV ORT_LIB_PATH=/opt/sherpa/lib ORT_PREFER_DYNAMIC_LINK=1 ORT_SKIP_DOWNLOAD=1
ENV CARGO_BUILD_JOBS=4
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake ffmpeg ca-certificates util-linux espeak-ng libprotobuf-dev libssl-dev pkg-config protobuf-compiler
COPY --from=build /opt/sherpa/lib/ /opt/sherpa/lib/
COPY --from=build /work/rust/target/release/vox-stt-cuda-worker /usr/local/bin/vox-stt-cuda-worker
COPY --from=build /work/rust/target/release/vox-kokoro-cuda-worker /usr/local/bin/
COPY --from=build /work/rust/target/release/vox /usr/local/bin/vox
COPY --from=build /work/src/vox/streaming/assets/silero_vad.onnx /usr/local/share/vox-stt/silero_vad.onnx
COPY --from=build /usr/local/cargo/ /usr/local/cargo/
COPY --from=build /usr/local/rustup/ /usr/local/rustup/
COPY --from=build /work/ /work/
ENV CARGO_HOME=/usr/local/cargo RUSTUP_HOME=/usr/local/rustup
ENV PATH=/usr/local/cargo/bin:$PATH
WORKDIR /work/rust
RUN cargo test --workspace --release --locked

FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04 AS vox
ENV LD_LIBRARY_PATH=/opt/sherpa/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
ENV HOME=/home/vox VOX_HOME=/home/vox/.vox
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl espeak-ng ffmpeg util-linux && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd --gid 10001 vox && \
    useradd --uid 10001 --gid vox --home-dir /home/vox --create-home --shell /usr/sbin/nologin vox && \
    install -d -o vox -g vox -m 0700 /home/vox/.vox
COPY --from=test /opt/sherpa/lib/ /opt/sherpa/lib/
COPY --from=test /usr/local/bin/vox /usr/local/bin/vox-stt-cuda-worker /usr/local/bin/vox-kokoro-cuda-worker /usr/local/bin/
COPY --from=test /usr/local/share/vox-stt/ /usr/local/share/vox-stt/
VOLUME /home/vox/.vox
EXPOSE 11435 9090
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD ["curl", "--fail", "--silent", "--output", "/dev/null", "http://127.0.0.1:11435/v1/health"]
USER vox
ENTRYPOINT ["/usr/local/bin/vox"]
CMD ["serve", "--host", "0.0.0.0"]

FROM test AS live-grpc-binary
RUN apt-get update && apt-get install -y --no-install-recommends jq && \
    cargo test -p vox --test mixed_cuda --release --no-run --locked --message-format=json > /tmp/vox-test-build.json && \
    install -m 755 "$(jq -er 'select(.reason == "compiler-artifact" and .target.name == "mixed_cuda" and .executable != null) | .executable' /tmp/vox-test-build.json)" /usr/local/bin/vox-live-grpc-test

FROM vox AS live-grpc-test
USER root
ENV PATH=/opt/vox-fixture-python/bin:$PATH
ENV PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends curl jq sox python3 python3-venv libsndfile1 && \
    python3 -m venv /opt/vox-fixture-python && \
    /opt/vox-fixture-python/bin/pip install --no-cache-dir 'numpy==2.3.5' 'pyarrow==22.0.0' 'soundfile==0.13.1' && \
    rm -rf /var/lib/apt/lists/*
COPY --from=live-grpc-binary /usr/local/bin/vox-live-grpc-test /usr/local/bin/
COPY experiments/speech-cuda/live-grpc.sh experiments/speech-cuda/fetch-model.sh experiments/speech-cuda/fetch-replay.sh experiments/speech-cuda/replay-clips.tsv experiments/speech-cuda/replay_fixtures.py experiments/speech-cuda/rust-turn-fixtures.py /opt/vox-gpu-fixtures/
COPY rust/vox-runtime/src/cuda/parakeet.sha256 rust/vox-runtime/src/cuda/kokoro.sha256 /opt/vox-gpu-fixtures/
COPY experiments/speech-cuda/turn-replay/fixtures.json experiments/speech-cuda/turn-replay/stage.sh /opt/vox-gpu-fixtures/turn-replay/
ENTRYPOINT ["/bin/bash", "/opt/vox-gpu-fixtures/live-grpc.sh"]

FROM debian:bookworm-slim AS bundled-models
RUN apt-get update && apt-get install -y --no-install-recommends bzip2 ca-certificates curl jq && \
    rm -rf /var/lib/apt/lists/*
WORKDIR /work
COPY experiments/speech-cuda/fetch-model.sh ./
COPY rust/vox-runtime/src/cuda/parakeet.sha256 rust/vox-runtime/src/cuda/kokoro.sha256 ./
COPY experiments/speech-cuda/turn-replay/fixtures.json ./
COPY rust/vox-chatterbox/fetch.sh ./chatterbox/
COPY rust/vox-runtime/src/cuda/chatterbox.sha256 ./chatterbox/model.sha256
COPY rust/bundle/fetch.sh rust/bundle/THIRD_PARTY.md rust/bundle/chatterbox-default-voice.wav ./
RUN bash fetch.sh

FROM vox AS service
LABEL org.opencontainers.image.source="https://github.com/eleven-am/vox"
COPY --chmod=755 rust/bundle/chatterbox-worker.sh /usr/local/bin/vox-chatterbox-cuda-worker
COPY --from=chatterbox-build /work/rust/vox-chatterbox/target/release/vox-chatterbox-cuda-worker /opt/chatterbox/bin/
COPY --from=chatterbox-runtime /runtime/ /opt/chatterbox/
COPY --from=chatterbox-runtime /licenses/ /usr/local/share/vox/licenses/

FROM service AS bundled
COPY --from=bundled-models /opt/vox/models/ /opt/vox/models/
COPY --from=bundled-models /usr/local/share/vox/licenses/ /usr/local/share/vox/licenses/

FROM ghcr.io/astral-sh/uv:0.10.0 AS context-uv

FROM ubuntu:24.04 AS context-assets
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl python3 python3-venv
COPY --from=context-uv /uv /usr/local/bin/uv
WORKDIR /opt/vox/context
COPY src/vox/__init__.py ./src/vox/
COPY src/vox/core/adapter_runtime.py src/vox/core/atomic_install.py src/vox/core/errors.py src/vox/core/ner.py src/vox/core/worker_host.py ./src/vox/core/
COPY src/vox/audio/codecs.py src/vox/audio/resampler.py src/vox/audio/pipeline.py ./src/vox/audio/
COPY src/vox/streaming/codecs.py ./src/vox/streaming/
COPY src/vox/speech_context/ ./src/vox/speech_context/
COPY rust/vox-runtime/vox/src/speech_context/bridge.py rust/vox-runtime/vox/src/speech_context/annotation.py ./
ENV PYTHONPATH=/opt/vox/context/src VOX_HOME=/opt/vox/context PYTHONDONTWRITEBYTECODE=1
RUN uv venv --python /usr/bin/python3 /opt/vox/context/bridge && \
    uv pip install --python /opt/vox/context/bridge/bin/python numpy==2.3.5 soundfile==0.13.1 soxr==1.0.0 cffi==2.0.0 pycparser==3.0 && \
    /usr/bin/python3 -c 'from vox.speech_context.runtime import install_speech_context_runtimes; install_speech_context_runtimes()'

FROM context-assets AS compatibility-assets
RUN uv venv --python /usr/bin/python3 /opt/vox/context/annotation && \
    curl --fail --silent --show-error --location --retry 3 \
        'https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl' \
        --output /tmp/en_core_web_sm-3.8.0-py3-none-any.whl && \
    printf '%s  %s\n' 1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85 /tmp/en_core_web_sm-3.8.0-py3-none-any.whl | sha256sum -c - && \
    uv pip install --python /opt/vox/context/annotation/bin/python 'spacy==3.8.14' /tmp/en_core_web_sm-3.8.0-py3-none-any.whl && \
    mkdir -p /opt/vox/context/runtime/ner && \
    /opt/vox/context/annotation/bin/python -c 'from vox.core.ner import preload_model; assert preload_model()'

FROM bundled AS compatibility
USER root
RUN apt-get update && apt-get install -y --no-install-recommends python3 libsndfile1 && rm -rf /var/lib/apt/lists/*
USER vox
COPY --from=compatibility-assets /opt/vox/context/ /opt/vox/context/
ENV VOX_SPEECH_CONTEXT_PYTHON=/opt/vox/context/bridge/bin/python \
    VOX_SPEECH_CONTEXT_BRIDGE=/opt/vox/context/bridge.py \
    VOX_ANNOTATION_PYTHON=/opt/vox/context/annotation/bin/python \
    VOX_ANNOTATION_BRIDGE=/opt/vox/context/annotation.py

FROM test AS compatibility-context-test
RUN apt-get update && apt-get install -y --no-install-recommends python3 libsndfile1 && rm -rf /var/lib/apt/lists/*
COPY --from=compatibility-assets /opt/vox/context/ /opt/vox/context/
ENV VOX_SPEECH_CONTEXT_PYTHON=/opt/vox/context/bridge/bin/python \
    VOX_SPEECH_CONTEXT_BRIDGE=/opt/vox/context/bridge.py \
    VOX_ANNOTATION_PYTHON=/opt/vox/context/annotation/bin/python \
    VOX_ANNOTATION_BRIDGE=/opt/vox/context/annotation.py
ENTRYPOINT ["cargo", "test", "--offline", "--release", "--locked", "-p", "vox", "--lib", "staged_analyzers_return", "--", "--ignored", "--nocapture"]

FROM context-assets AS context-smoke
RUN apt-get update && apt-get install -y --no-install-recommends espeak-ng ffmpeg && rm -rf /var/lib/apt/lists/*

FROM test AS voice-test-binary
RUN apt-get update && apt-get install -y --no-install-recommends jq && \
    cargo test -p vox --test voices --release --no-run --locked --message-format=json > /tmp/vox-voice-test.json && \
    install -m 755 "$(jq -er 'select(.reason == "compiler-artifact" and .target.name == "voices" and .executable != null) | .executable' /tmp/vox-voice-test.json)" /usr/local/bin/vox-voice-test

FROM bundled AS voice-test
USER root
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
COPY --from=voice-test-binary /usr/local/bin/vox-voice-test /usr/local/bin/
ENV VOX_HTTP_TEST_ASSETS=/opt/vox/models
ENV VOX_HTTP_TEST_SILERO=/usr/local/share/vox-stt/silero_vad.onnx
ENV VOX_CUDA_TEST_BIN_DIR=/usr/local/bin
ENTRYPOINT ["/usr/local/bin/vox-voice-test"]
CMD ["--ignored", "--exact", "chatterbox_voices_persist_and_resolve_across_http_and_live_grpc"]

FROM voice-test-binary AS compatibility-test-binary
RUN cargo test -p vox --test http_audio --release --no-run --locked --message-format=json > /tmp/vox-http-audio-test.json && \
    install -m 755 "$(jq -er 'select(.reason == "compiler-artifact" and .target.name == "http_audio" and .executable != null) | .executable' /tmp/vox-http-audio-test.json)" /usr/local/bin/vox-http-audio-test

FROM compatibility AS compatibility-test
USER root
RUN apt-get update && apt-get install -y --no-install-recommends curl python3-venv && \
    python3 -m venv /opt/vox-contract-python && \
    /opt/vox-contract-python/bin/pip install --no-cache-dir 'openai==2.15.0' 'websockets==16.0' && \
    rm -rf /var/lib/apt/lists/*
ENV PATH=/opt/vox-contract-python/bin:$PATH
ENV VOX_HTTP_TEST_ASSETS=/opt/vox/models \
    VOX_HTTP_TEST_SILERO=/usr/local/share/vox-stt/silero_vad.onnx \
    VOX_CUDA_TEST_BIN_DIR=/usr/local/bin
COPY --from=compatibility-test-binary /usr/local/bin/vox-http-audio-test /usr/local/bin/
ENTRYPOINT ["/usr/local/bin/vox-http-audio-test", "--ignored", "--nocapture"]

FROM vox AS release
