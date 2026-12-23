#!/usr/bin/env bash
set -euo pipefail

curl --fail --silent --show-error --location --retry 3 https://github.com/microsoft/onnxruntime/releases/download/v1.31.0/onnxruntime-linux-x64-gpu_cuda12-1.31.0.tgz --output ort.tgz
printf '%s  %s\n' 62d3af5269af2143b5d37494337573f1ffb8885f3ad7477ae0cb1cc79c8dedfd ort.tgz | sha256sum --check
mkdir -p /opt/ort
tar -xzf ort.tgz -C /opt/ort --strip-components=1

curl --fail --silent --show-error --location --retry 3 https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/libcudnn9-cuda-12_9.28.1.4-1_amd64.deb --output cudnn.deb
printf '%s  %s\n' 01308565dc6985ec0f8e522141c25eeed15e8f9b6bbdccb6169522f9f964dbfc cudnn.deb | sha256sum --check
dpkg-deb --extract cudnn.deb .
mkdir -p /opt/cudnn
cp -P usr/lib/x86_64-linux-gnu/libcudnn*.so.9* /opt/cudnn/
cp usr/share/doc/libcudnn9-cuda-12/copyright /opt/cudnn/COPYRIGHT
