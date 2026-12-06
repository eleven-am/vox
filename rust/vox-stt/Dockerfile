FROM rust:1.93-bookworm AS build
ARG SHERPA_ARCHIVE=sherpa-onnx-v2.0.3-cuda-12.x-cudnn-9.x-onnxruntime1.28.2-linux-x64-gpu.tar.bz2
ARG SHERPA_SHA256=240afaa2788151d03be43da257c90c95400f298b8bc81e6934534cb97a25b483
ENV SHERPA_ONNX_LIB_DIR=/opt/sherpa/lib
ENV LD_LIBRARY_PATH=/opt/sherpa/lib

RUN apt-get update && apt-get install -y --no-install-recommends bzip2 curl ca-certificates
RUN mkdir -p /opt/sherpa && \
    curl --fail --silent --show-error --location --retry 3 \
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/${SHERPA_ARCHIVE}" \
        --output /tmp/sherpa.tar.bz2 && \
    printf '%s  %s\n' "$SHERPA_SHA256" /tmp/sherpa.tar.bz2 | sha256sum -c - && \
    tar -xjf /tmp/sherpa.tar.bz2 -C /opt/sherpa --strip-components=1 && \
    test -f /opt/sherpa/lib/libonnxruntime_providers_cuda.so

WORKDIR /work/rust/vox-stt
COPY rust/vox-stt/Cargo.toml rust/vox-stt/Cargo.lock ./
COPY rust/vox-stt/src/ ./src/
COPY rust/vox-stt/tests/ ./tests/
COPY src/vox/streaming/assets/silero_vad.onnx /work/src/vox/streaming/assets/silero_vad.onnx
RUN rustup component add rustfmt && cargo fmt --check && \
    cargo build --release --locked && cargo test --release --no-run --locked

FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04 AS test
ENV SHERPA_ONNX_LIB_DIR=/opt/sherpa/lib
ENV LD_LIBRARY_PATH=/opt/sherpa/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
RUN apt-get update && apt-get install -y --no-install-recommends build-essential ffmpeg ca-certificates util-linux
COPY --from=build /opt/sherpa/lib/ /opt/sherpa/lib/
COPY --from=build /work/rust/vox-stt/target/release/vox-stt-cuda-worker /usr/local/bin/vox-stt-cuda-worker
COPY --from=build /work/src/vox/streaming/assets/silero_vad.onnx /usr/local/share/vox-stt/silero_vad.onnx
COPY --from=build /usr/local/cargo/ /usr/local/cargo/
COPY --from=build /usr/local/rustup/ /usr/local/rustup/
COPY --from=build /work/ /work/
ENV CARGO_HOME=/usr/local/cargo RUSTUP_HOME=/usr/local/rustup
ENV PATH=/usr/local/cargo/bin:$PATH
WORKDIR /work/rust/vox-stt
RUN cargo test --release --locked

ENTRYPOINT ["/usr/local/bin/vox-stt-cuda-worker"]
