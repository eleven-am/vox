FROM rust:1.99-bookworm@sha256:e6f2cff35d0f309acf8433b4f05878ed77092602c5065cc81801177da0bb3a9c AS build
WORKDIR /work
ENV ORT_SKIP_DOWNLOAD=1 CARGO_BUILD_JOBS=4
ENV SHERPA_ONNX_LIB_DIR=/opt/sherpa/lib
ENV LD_LIBRARY_PATH=/opt/sherpa/lib
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl bzip2 pkg-config libssl-dev
RUN curl --fail --silent --show-error --location --retry 3 https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/sherpa-onnx-v2.0.3-cuda-12.x-cudnn-9.x-onnxruntime1.28.2-linux-x64-gpu.tar.bz2 --output /tmp/sherpa.tar.bz2 && printf '%s  %s\n' 240afaa2788151d03be43da257c90c95400f298b8bc81e6934534cb97a25b483 /tmp/sherpa.tar.bz2 | sha256sum --check && mkdir -p /opt/sherpa && tar -xjf /tmp/sherpa.tar.bz2 -C /opt/sherpa --strip-components=1
COPY rust/ rust/
WORKDIR /work/rust/vox-chatterbox
RUN rustup component add rustfmt && cargo fmt --check && cargo test --locked --release && cargo build --locked --release --bins
RUN cargo build --release --locked --manifest-path /work/rust/Cargo.toml --package vox-tts --bins

FROM debian:bookworm-slim AS ort
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl
WORKDIR /work
COPY rust/vox-chatterbox/runtime.sh .
RUN bash runtime.sh

FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04
LABEL org.opencontainers.image.source="https://github.com/eleven-am/vox"
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
ENV ORT_DYLIB_PATH=/opt/ort/lib/libonnxruntime.so.1.31.0
ENV LD_LIBRARY_PATH=/opt/cudnn:/opt/ort/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl espeak-ng python3 && rm -rf /var/lib/apt/lists/*
COPY --from=ort /opt/ort/ /opt/ort/
COPY --from=ort /opt/cudnn/ /opt/cudnn/
COPY --from=build /work/rust/vox-chatterbox/target/release/chatterbox /usr/local/bin/
COPY --from=build /work/rust/vox-chatterbox/target/release/baseline /usr/local/bin/
COPY --from=build /work/rust/target/release/vox-kokoro-cuda-worker /usr/local/bin/
COPY --from=build /opt/sherpa/lib/ /opt/sherpa/lib/
COPY rust/vox-runtime/src/cuda/chatterbox.sha256 /usr/local/share/vox-chatterbox/model.sha256
COPY rust/vox-chatterbox/fetch.sh /usr/local/share/vox-chatterbox/fetch.sh
COPY rust/vox-chatterbox/measure.py /usr/local/share/vox-chatterbox/measure.py
ENTRYPOINT ["/usr/local/bin/chatterbox"]
