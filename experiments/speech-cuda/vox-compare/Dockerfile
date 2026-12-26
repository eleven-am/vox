ARG VOX_BENCH_BASE
FROM ${VOX_BENCH_BASE}
RUN /opt/vox-fixture-python/bin/pip install --no-cache-dir --only-binary=:all: 'grpcio==1.80.0' 'protobuf==6.33.6'
WORKDIR /opt/vox-compare
COPY proto/python/vox/grpc/vox_pb2.py proto/python/vox/grpc/vox_pb2_grpc.py vox/grpc/
COPY experiments/speech-cuda/vox-compare/replay.py experiments/speech-cuda/vox-compare/test_replay.py experiments/speech-cuda/vox-compare/run.sh experiments/speech-cuda/vox-compare/serve.sh ./
COPY experiments/speech-cuda/vox-compare/contract.py experiments/speech-cuda/vox-compare/test_contract.py experiments/speech-cuda/vox-compare/transcript.py ./
ENTRYPOINT ["/bin/bash", "/opt/vox-compare/run.sh"]
