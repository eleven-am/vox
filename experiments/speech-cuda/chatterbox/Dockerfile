FROM rust:1.100-bookworm AS build
WORKDIR /work
ENV ORT_SKIP_DOWNLOAD=1
ENV SHERPA_ONNX_LIB_DIR=/opt/sherpa/lib
ENV LD_LIBRARY_PATH=/opt/sherpa/lib
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl bzip2 pkg-config libssl-dev
RUN curl --fail --silent --show-error --location --retry 3 https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/sherpa-onnx-v2.0.3-cuda-12.x-cudnn-9.x-onnxruntime1.28.2-linux-x64-gpu.tar.bz2 --output /tmp/sherpa.tar.bz2 && printf '%s  %s\n' 240afaa2788151d03be43da257c90c95400f298b8bc81e6934534cb97a25b483 /tmp/sherpa.tar.bz2 | sha256sum --check && mkdir -p /opt/sherpa && tar -xjf /tmp/sherpa.tar.bz2 -C /opt/sherpa --strip-components=1
COPY rust/ rust/
COPY experiments/speech-cuda/chatterbox/ experiments/speech-cuda/chatterbox/
WORKDIR /work/experiments/speech-cuda/chatterbox
RUN rustup component add rustfmt && cargo fmt --check && cargo test --locked --release && cargo build --locked --release --bins
RUN cargo build --release --locked --manifest-path /work/rust/Cargo.toml --package vox-tts --bins

FROM debian:bookworm-slim AS ort
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl
RUN curl --fail --silent --show-error --location --retry 3 https://github.com/microsoft/onnxruntime/releases/download/v1.31.0/onnxruntime-linux-x64-gpu_cuda12-1.31.0.tgz --output /tmp/ort.tgz && printf '%s  %s\n' 62d3af5269af2143b5d37494337573f1ffb8885f3ad7477ae0cb1cc79c8dedfd /tmp/ort.tgz | sha256sum --check && mkdir -p /opt/ort && tar -xzf /tmp/ort.tgz -C /opt/ort --strip-components=1
RUN curl --fail --silent --show-error --location --retry 3 https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/libcudnn9-cuda-12_9.28.1.4-1_amd64.deb --output /tmp/cudnn.deb && printf '%s  %s\n' 01308565dc6985ec0f8e522141c25eeed15e8f9b6bbdccb6169522f9f964dbfc /tmp/cudnn.deb | sha256sum --check && dpkg-deb --extract /tmp/cudnn.deb /tmp/cudnn && mkdir -p /opt/cudnn && cp -P /tmp/cudnn/usr/lib/x86_64-linux-gnu/libcudnn*.so.9* /opt/cudnn/

FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04
LABEL org.opencontainers.image.source="https://github.com/eleven-am/vox"
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
ENV ORT_DYLIB_PATH=/opt/ort/lib/libonnxruntime.so.1.31.0
ENV LD_LIBRARY_PATH=/opt/cudnn:/opt/ort/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl espeak-ng python3 && rm -rf /var/lib/apt/lists/*
COPY --from=ort /opt/ort/ /opt/ort/
COPY --from=ort /opt/cudnn/ /opt/cudnn/
COPY --from=build /work/experiments/speech-cuda/chatterbox/target/release/chatterbox /usr/local/bin/
COPY --from=build /work/experiments/speech-cuda/chatterbox/target/release/baseline /usr/local/bin/
COPY --from=build /work/rust/target/release/vox-kokoro-cuda-worker /work/rust/target/release/vox-pocket-cuda-worker /usr/local/bin/
COPY --from=build /opt/sherpa/lib/ /opt/sherpa/lib/
COPY experiments/speech-cuda/chatterbox/model.sha256 /usr/local/share/vox-chatterbox/model.sha256
COPY experiments/speech-cuda/chatterbox/fetch.sh /usr/local/share/vox-chatterbox/fetch.sh
COPY experiments/speech-cuda/chatterbox/measure.py /usr/local/share/vox-chatterbox/measure.py
ENTRYPOINT ["/usr/local/bin/chatterbox"]
