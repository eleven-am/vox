# Private Rust Vox microphone check

This client requires an isolated GPU test Pod with the Rust Vox test image and its public model assets staged in `/assets`. The replay runner's `stage` command prepares those same paths. Inside the isolated Pod, start Vox bound to loopback:

```sh
/usr/local/bin/vox serve \
  /assets/parakeet /assets/parakeet/source.wav \
  /usr/local/share/vox-stt/silero_vad.onnx \
  /assets/kokoro /assets/smart-turn.onnx 127.0.0.1:50051
```

Forward the test Pod's gRPC port to loopback on your machine, for example:

```sh
kubectl -n default port-forward --address 127.0.0.1 pod/<isolated-rust-vox-pod> 50051:50051
```

The client uses the repository's existing gRPC stubs. Run with prebuilt Python packages; it does not compile Rust, start a model, or require the full Python Vox server:

```sh
env PYTHONPATH=src uv run --no-project --no-build \
  --with 'grpcio>=1.80.0' --with 'protobuf>=6.31.1,<7' --with sounddevice \
  python -B examples/rust_mic_echo.py
```

Choose a different loopback `--port` if needed. If the isolated server requires a key, supply it via `VOX_API_KEY`, not on the command line. The client sends live mic frames to that server only and does not save audio or transcripts. The current final text appears in the terminal and is sent back to Vox to synthesize. Press Ctrl-C to disconnect.

Wear headphones. Say “Correct,” then try “Yes … but actually make it Tuesday,” and a sentence with a longer pause. To keep the reply speaking long enough to interrupt it, rerun with `--long-reply`. This checks direct gRPC playback, not browser WebRTC or room echo cancellation.

- **Vox speech end → final text** uses Vox's endpoint timestamp mapped onto the capture clock. It estimates the handoff delay; it does not independently annotate your last spoken word.
- **VAD onset → device silence** uses the first locally muted playback frame and the audio device's scheduled output time. VAD reports detected onset, not the physical instant your voice began, and scheduled output is not an acoustic measurement.

The client stops on audio overrun rather than buffering enough audio to invalidate those measurements. The device must support mono, 48 kHz, full-duplex audio.
