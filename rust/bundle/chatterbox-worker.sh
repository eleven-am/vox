#!/bin/sh
set -eu
export ORT_DYLIB_PATH=/opt/chatterbox/ort/libonnxruntime.so.1.31.0
export LD_LIBRARY_PATH=/opt/chatterbox/cudnn:/opt/chatterbox/ort:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
exec /opt/chatterbox/bin/vox-chatterbox-cuda-worker "$@"
