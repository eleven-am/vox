FROM rust:1.99-bookworm AS build
ARG SHERPA_ARCHIVE=sherpa-onnx-v2.0.3-cuda-12.x-cudnn-9.x-onnxruntime1.28.2-linux-x64-gpu.tar.bz2
ARG SHERPA_SHA256=240afaa2788151d03be43da257c90c95400f298b8bc81e6934534cb97a25b483
ENV SHERPA_ONNX_LIB_DIR=/opt/sherpa/lib
ENV LD_LIBRARY_PATH=/opt/sherpa/lib
ENV ORT_LIB_PATH=/opt/sherpa/lib ORT_PREFER_DYNAMIC_LINK=1 ORT_SKIP_DOWNLOAD=1

RUN apt-get update && apt-get install -y --no-install-recommends bzip2 curl ca-certificates libprotobuf-dev libssl-dev pkg-config protobuf-compiler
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

FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04 AS test
ENV SHERPA_ONNX_LIB_DIR=/opt/sherpa/lib
ENV LD_LIBRARY_PATH=/opt/sherpa/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
ENV ORT_LIB_PATH=/opt/sherpa/lib ORT_PREFER_DYNAMIC_LINK=1 ORT_SKIP_DOWNLOAD=1
RUN apt-get update && apt-get install -y --no-install-recommends build-essential ffmpeg ca-certificates util-linux espeak-ng libprotobuf-dev libssl-dev pkg-config protobuf-compiler
COPY --from=build /opt/sherpa/lib/ /opt/sherpa/lib/
COPY --from=build /work/rust/target/release/vox-stt-cuda-worker /usr/local/bin/vox-stt-cuda-worker
COPY --from=build /work/rust/target/release/vox-kokoro-cuda-worker /usr/local/bin/vox-kokoro-cuda-worker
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
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates espeak-ng ffmpeg util-linux && \
    rm -rf /var/lib/apt/lists/*
COPY --from=test /opt/sherpa/lib/ /opt/sherpa/lib/
COPY --from=test /usr/local/bin/vox /usr/local/bin/vox-stt-cuda-worker /usr/local/bin/vox-kokoro-cuda-worker /usr/local/bin/
COPY --from=test /usr/local/share/vox-stt/ /usr/local/share/vox-stt/
ENTRYPOINT ["/usr/local/bin/vox"]
