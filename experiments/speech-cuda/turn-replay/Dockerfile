FROM rust:1.99-bookworm AS build
ARG SHERPA_SHA256=240afaa2788151d03be43da257c90c95400f298b8bc81e6934534cb97a25b483
ARG SHERPA_ARCHIVE=sherpa-onnx-v2.0.3-cuda-12.x-cudnn-9.x-onnxruntime1.28.2-linux-x64-gpu.tar.bz2
ENV SHERPA_ONNX_LIB_DIR=/opt/sherpa/lib
ENV LD_LIBRARY_PATH=/opt/sherpa/lib
ENV ORT_LIB_PATH=/opt/sherpa/lib
ENV ORT_PREFER_DYNAMIC_LINK=1
ENV ORT_SKIP_DOWNLOAD=1
RUN apt-get update && apt-get install -y --no-install-recommends bzip2 curl jq ca-certificates libssl-dev pkg-config
RUN mkdir -p /opt/sherpa && \
    curl -fsSL --retry 2 "https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/$SHERPA_ARCHIVE" -o /tmp/sherpa.tar.bz2 && \
    printf '%s  %s\n' "$SHERPA_SHA256" /tmp/sherpa.tar.bz2 | sha256sum --check --status && \
    tar -xjf /tmp/sherpa.tar.bz2 -C /opt/sherpa --strip-components=1 && \
    test -f /opt/sherpa/lib/libonnxruntime_providers_cuda.so
WORKDIR /work
COPY rust/ rust/
COPY proto/vox.proto proto/vox.proto
COPY src/vox/streaming/assets/silero_vad.onnx src/vox/streaming/assets/silero_vad.onnx
COPY experiments/speech-cuda/turn-replay/ experiments/speech-cuda/turn-replay/
RUN cargo test --manifest-path rust/Cargo.toml -p vox-stt --release --locked --features turn-replay --no-run && \
    cargo build --manifest-path rust/Cargo.toml --release --locked -p vox-stt --bin vox-stt-cuda-worker && \
    cargo build --manifest-path experiments/speech-cuda/turn-replay/Cargo.toml --release && \
    cargo test --manifest-path experiments/speech-cuda/turn-replay/Cargo.toml --release --no-run

FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04 AS replay-base
ENV LD_LIBRARY_PATH=/opt/sherpa/lib
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl jq sox python3 python3-venv libsndfile1 && \
    rm -rf /var/lib/apt/lists/*
WORKDIR /work
COPY --from=build /opt/sherpa/lib/ /opt/sherpa/lib/
COPY --from=build /work/rust/target/release/vox-stt-cuda-worker /usr/local/bin/vox-stt-cuda-worker
COPY --from=build /work/experiments/speech-cuda/turn-replay/target/release/vox-turn-replay /usr/local/bin/vox-turn-replay
COPY --from=build /work/src/vox/streaming/assets/silero_vad.onnx /usr/local/share/vox-turn-replay/silero.onnx
COPY experiments/speech-cuda/replay-clips.tsv experiments/speech-cuda/fetch-replay.sh experiments/speech-cuda/fetch-model.sh experiments/speech-cuda/replay_fixtures.py experiments/speech-cuda/rust-turn-fixtures.py /work/fixtures/
COPY experiments/speech-cuda/turn-replay/fixtures.json experiments/speech-cuda/turn-replay/stage.sh experiments/speech-cuda/turn-replay/parity.py experiments/speech-cuda/turn-replay/run.sh /work/fixtures/turn-replay/

FROM replay-base AS verification
RUN apt-get update && apt-get install -y --no-install-recommends build-essential ffmpeg util-linux espeak-ng libprotobuf-dev libssl-dev protobuf-compiler && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /usr/local/cargo/ /usr/local/cargo/
COPY --from=build /usr/local/rustup/ /usr/local/rustup/
COPY --from=build /work/ /work/
ENV PATH=/usr/local/cargo/bin:$PATH
ENV CARGO_HOME=/usr/local/cargo
ENV RUSTUP_HOME=/usr/local/rustup
ENV SHERPA_ONNX_LIB_DIR=/opt/sherpa/lib
ENV ORT_LIB_PATH=/opt/sherpa/lib
ENV ORT_PREFER_DYNAMIC_LINK=1
ENV ORT_SKIP_DOWNLOAD=1
RUN cargo test --manifest-path rust/Cargo.toml --workspace --release --locked --features vox-stt/turn-replay && \
    cargo test --manifest-path experiments/speech-cuda/turn-replay/Cargo.toml --release --locked && \
    cargo test --manifest-path rust/Cargo.toml -p vox-stt --release --locked --test cuda --no-run --message-format=json > /tmp/vox-stt-cuda-build.json && \
    install -m 755 "$(jq -er 'select(.reason == "compiler-artifact" and .target.name == "cuda" and .executable != null) | .executable' /tmp/vox-stt-cuda-build.json)" /usr/local/bin/vox-stt-cuda-test

FROM replay-base AS replay
ENV PYTHONDONTWRITEBYTECODE=1
ENV PATH=/opt/replay/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg util-linux && \
    rm -rf /var/lib/apt/lists/* && python3 -m venv /opt/replay && \
    /opt/replay/bin/pip install --no-cache-dir 'numpy==2.3.5' 'pyarrow==22.0.0' 'soundfile==0.13.1' 'onnxruntime==1.28.0'
COPY --from=verification /usr/local/bin/vox-turn-replay /usr/local/bin/vox-turn-replay
COPY --from=verification /usr/local/bin/vox-stt-cuda-test /usr/local/bin/vox-stt-cuda-test
COPY --from=verification /work/src/vox/streaming/assets/silero_vad.onnx /work/src/vox/streaming/assets/silero_vad.onnx
ENTRYPOINT ["/bin/bash", "/work/fixtures/turn-replay/run.sh"]
