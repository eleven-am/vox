# Kokoro CUDA probe

This disposable Linux x86-64 executable runs one fixed English sentence through Kokoro v1.0 FP32 with `af_heart`. It uses Sherpa-ONNX 2.0.3 and ONNX Runtime 1.28.2's CUDA provider. It does not import Vox, serve requests, or need Python or PyTorch.

The probe loads Kokoro, runs one untimed synthesis for the WAV, then measures ten unprofiled runs. It prints model load time, median warm synthesis time, audio duration, and real-time factor (synthesis time divided by audio duration; less than one is faster than real time). A separate profiled run checks that executed matrix multiplication, convolution, and attention operations use CUDA. CPU shape and bookkeeping operations are allowed. A failed CUDA check leaves the trace available for inspection when ONNX Runtime produced one, but does not write a new WAV.

The GitHub workflow builds the image, tests the trace check, and verifies that the executable fails without a GPU. Only a tag matching `kokoro-cuda-probe-vX.Y.Z` publishes, exclusively to `ghcr.io/eleven-am/kokoro-cuda-probe:X.Y.Z`. Branch builds do not publish. The runner does not have an NVIDIA GPU. Do not build on the Mac.

Run the exact image digest in a one-off job on the RTX 5060 Ti with an NVIDIA GPU allocated and a writable `/output` volume. The ONNX Runtime CUDA memory arena is limited to 1.25 GiB; that is not a cap on all process VRAM. Record the reported timings and listen to `kokoro.wav`. Keep `kokoro-cuda-trace.json` as evidence of which provider executed each operation. There is no live-call or production performance claim from this standalone test.
