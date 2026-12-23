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

WORKDIR /work
COPY experiments/speech-cuda/Cargo.toml ./
COPY experiments/speech-cuda/src/ ./src/
RUN rustup component add rustfmt && cargo fmt --check && \
    cargo test --release && cargo build --release

FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04
LABEL org.opencontainers.image.source="https://github.com/eleven-am/vox"
ENV LD_LIBRARY_PATH=/opt/sherpa/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl espeak-ng jq libarchive-tools sox && \
    apt-get clean
COPY --from=build /opt/sherpa/lib/ /opt/sherpa/lib/
COPY --from=build /work/target/release/speech-cuda-probes /usr/local/bin/speech-cuda-probes
COPY --chmod=755 experiments/speech-cuda/fetch-model.sh /usr/local/bin/fetch-speech-model
COPY rust/vox-runtime/src/cuda/parakeet.sha256 rust/vox-runtime/src/cuda/kokoro.sha256 /usr/local/bin/
COPY --chmod=755 experiments/speech-cuda/fetch-replay.sh /usr/local/bin/fetch-speech-replay
COPY experiments/speech-cuda/replay-clips.tsv /usr/local/share/speech-replay/clips.tsv
COPY --chmod=755 experiments/speech-cuda/run-probe.sh /usr/local/bin/run-speech-probe
WORKDIR /output
ENTRYPOINT ["/usr/local/bin/run-speech-probe"]
