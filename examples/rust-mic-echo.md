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
env PYTHONPATH=src uv run --no-project --python 3.13 --no-build \
  --with 'grpcio>=1.80.0' --with 'protobuf>=6.31.1,<7' \
  --with 'pyobjc-framework-AVFoundation==13.1' python -B examples/rust_mic_echo.py
```

Choose a different loopback `--port` if needed. Add `--prefill-ms 120` for a tunnel that delivers audio in bursts. If the isolated server requires a key, supply it via `VOX_API_KEY`, not on the command line. The client sends live mic frames to that server only and does not save audio or transcripts. The current final text appears in the terminal and is sent back to Vox to synthesize. Press Ctrl-C to disconnect.

On macOS, the client uses AVAudioEngine voice processing for both mic capture and speaker output. It does not open a raw mic if echo cancellation is unavailable. Use the built-in mic and speakers at a normal volume, and let one full reply play while you stay quiet. Vox should not print an additional transcript or report an interruption. Rerun with `--long-reply` to speak over a longer reply. It should go quiet and echo your new words on the same call. If macOS prompts for mic access, grant it to the app you use to run the test.

- **Vox speech end → final text** uses Vox's endpoint timestamp mapped onto the capture clock. It estimates the handoff delay; it does not independently annotate your last spoken word.
- **VAD onset → device silence** uses the first locally muted playback frame and the audio device's scheduled output time. VAD reports detected onset, not the physical instant your voice began, and scheduled output is not an acoustic measurement.
- **Playback underrun** means audio did not reach the device in time. Playback prefills with 60 ms by default to absorb jitter. A server-requested hold is not an underrun.
- **Playback overrun** means more than 320 ms of audio queued up. The client reports and skips only the excess oldest audio so the call does not end or fall progressively behind.

The client still stops if microphone capture cannot keep up. Its gRPC stream uses 48 kHz mono PCM.

## Private LiteLLM agent

Forward the isolated Vox server as above. The client uses
`osiris/foundation` through Roy's LiteLLM gateway and does not fall back to a
paid model. Pass the key only to the client process:

```sh
OPENAI_API_KEY="$(security find-generic-password -s litellm-roy-personal -w)" \
PYTHONPATH=src uv run --no-project --python 3.13 --no-build \
  --with 'grpcio>=1.80.0' --with 'protobuf>=6.31.1,<7' --with httpx \
  --with 'pyobjc-framework-AVFoundation==13.1' python -B examples/rust_mic_echo.py \
  --port 50052 --agent --prefill-ms 120
```

Add `--tts chatterbox` to use Chatterbox instead of the default Kokoro. Start the
bundled isolated server with `VOX_CHATTERBOX_REFERENCE_WAV` pointing to its synthetic
reference WAV. The client checks that Vox selected `chatterbox-tts-turbo:0.1.7` with the
`configured` voice and does not play an unexpected fallback.

In agent mode previews are on by default. The gateway receives transcript text
and up to eight earlier turns from this call, never audio. Uncommitted previews
can be sent to the model. The client sends one complete short reply to Vox
after the final transcript, reusing a matching draft when available. Vox still
streams the resulting audio.
History keeps finalized user text and assistant replies that Vox completed
without cancellation. It is not saved and clears on disconnect.

Use `--previews off` for comparison. Warm the model once, then alternate modes
on the same recorded inputs. Report skipped turns separately.
If speech resumes while a committed reply is waiting to start, Vox can reject
that start and the client reports it as skipped.

`Last word → first speaker audio` uses Vox's estimated speech-end timestamp
and the first non-silent PCM sample scheduled for speaker output. It includes
network delivery and buffering, but is not an acoustic measurement.
`Agent draft` reports the head start and the remaining time from final transcript
to complete reply text. A rejected reply reports a sanitized reason and does
not close the call when the error is recoverable and tied to that reply.
Revoked or mismatched drafts never enter the response queue.
