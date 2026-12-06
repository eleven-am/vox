FROM rust:1.93-bookworm AS build
ARG SHERPA_VERSION=2.0.3
ARG SHERPA_ARCHIVE=sherpa-onnx-v2.0.3-cuda-12.x-cudnn-9.x-onnxruntime1.28.2-linux-x64-gpu.tar.bz2
ARG SHERPA_SHA256=240afaa2788151d03be43da257c90c95400f298b8bc81e6934534cb97a25b483
ARG KOKORO_ARCHIVE=kokoro-multi-lang-v1_0.tar.bz2
ARG KOKORO_SHA256=60703707bc05ccd48d60e1eb723f38b07d6e474795a0b6a588d7220400e0f7a4
ENV SHERPA_ONNX_LIB_DIR=/opt/sherpa/lib
ENV LD_LIBRARY_PATH=/opt/sherpa/lib

RUN apt-get update && apt-get install -y --no-install-recommends bzip2 curl ca-certificates
RUN mkdir -p /opt/sherpa && \
    curl --fail --silent --show-error --location --retry 3 \
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/v${SHERPA_VERSION}/${SHERPA_ARCHIVE}" \
        --output /tmp/sherpa.tar.bz2 && \
    printf '%s  %s\n' "$SHERPA_SHA256" /tmp/sherpa.tar.bz2 | sha256sum -c - && \
    tar -xjf /tmp/sherpa.tar.bz2 -C /opt/sherpa --strip-components=1 && \
    test -f /opt/sherpa/lib/libonnxruntime_providers_cuda.so

WORKDIR /work
COPY Cargo.toml ./
COPY src/ ./src/
RUN rustup component add rustfmt && cargo fmt --check && \
    cargo test --release && cargo build --release

RUN mkdir -p /opt/kokoro && \
    curl --fail --silent --show-error --location --retry 3 \
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/${KOKORO_ARCHIVE}" \
        --output /tmp/kokoro.tar.bz2 && \
    printf '%s  %s\n' "$KOKORO_SHA256" /tmp/kokoro.tar.bz2 | sha256sum -c - && \
    tar -xjf /tmp/kokoro.tar.bz2 -C /opt/kokoro --strip-components=1

FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04
LABEL org.opencontainers.image.source="https://github.com/eleven-am/vox"
ENV LD_LIBRARY_PATH=/opt/sherpa/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
ENV KOKORO_MODEL_DIR=/opt/kokoro
COPY --from=build /opt/sherpa/lib/ /opt/sherpa/lib/
COPY --from=build /opt/kokoro/ /opt/kokoro/
COPY --from=build /work/target/release/kokoro-cuda-probe /usr/local/bin/kokoro-cuda-probe
WORKDIR /output
ENTRYPOINT ["/usr/local/bin/kokoro-cuda-probe"]
