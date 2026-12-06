import shutil
import sys
from pathlib import Path

import onnx
import onnxruntime
from onnxruntime.transformers.float16 import convert_float_to_float16
from onnxruntime.transformers.onnx_model import OnnxModel


def convert_stage(source, output, stage):
    original = source / f"{stage}.onnx"
    fp16 = convert_float_to_float16(str(original), keep_io_types=True)
    OnnxModel(fp16).topological_sort(is_deterministic=True)
    target = output / f"{stage}.onnx"
    onnx.save_model(
        fp16,
        target,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=f"{stage}.weights",
        size_threshold=1024,
    )
    onnx.checker.check_model(str(target), full_check=True)
    serialized = onnx.load(target, load_external_data=False)
    fp16_initializers = sum(
        tensor.data_type == onnx.TensorProto.FLOAT16 for tensor in serialized.graph.initializer
    )
    if not fp16_initializers:
        raise ValueError(f"{stage} has no FP16 initializers")
    if stage == "encoder":
        metadata = {entry.key: entry.value for entry in serialized.metadata_props}
        if metadata.get("chunk_size_ms") != "160" or metadata.get("chunk_shift") != "16":
            raise ValueError("the encoder metadata does not describe the 160 ms export")
    if stage == "decoder":
        onnxruntime.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    print(f"{stage}: {fp16_initializers} FP16 initializers", flush=True)


def main(source, output):
    output.mkdir()
    for stage in ("encoder", "decoder", "joiner"):
        convert_stage(source, output, stage)
    shutil.copyfile(source / "tokens.txt", output / "tokens.txt")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
