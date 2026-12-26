# Vox Conversation Event Guide

This guide describes how a client or agent process should use Vox conversation
streaming over PondSocket, gRPC, or Vox-hosted WebRTC.

The conversation API is agent-facing. The caller owns LLM text generation. Vox
owns VAD, STT, EOU scoring, turn state, TTS, and interruption signaling. With
the PondSocket and gRPC APIs the caller also owns microphone capture and playback.
With the RTC API, Vox owns the browser media connection and the caller owns the
control stream.

## Acoustic Echo Cancellation

If assistant audio is played through loudspeakers, the client or agent process
must run acoustic echo cancellation before sending microphone audio to Vox.
Otherwise the microphone can capture Vox's own TTS, causing VAD to report user
speech during assistant playback.

Recommended client-side capture settings:

- Enable acoustic echo cancellation.
- Enable noise suppression where available.
- Enable automatic gain control only if it improves your microphone path; AGC can
  sometimes amplify room echo.
- Send Vox the post-AEC microphone signal, not raw microphone audio.

For browser/WebRTC clients, request these constraints on the microphone track:

```js
const stream = await navigator.mediaDevices.getUserMedia({
  audio: {
    echoCancellation: true,
    noiseSuppression: true,
    autoGainControl: true
  }
});
```

Vox also has a server-side self-echo guard: when a possible interruption
transcribes as text that closely matches the active assistant response, Vox emits
`interruption.false_positive` and resumes instead of cancelling itself. This is a
safety net, not a replacement for AEC. True AEC needs the far-end playback
reference before the speaker audio leaks into the microphone.

For non-empty final transcripts, the RTC path may also compare recent mic audio
with paced assistant playout. That comparison supports echo rejection, but raw
audio correlation or speech-like acoustics can never cancel a response alone.

While assistant audio is active, Vox uses stricter interruption evidence by
default:

- `speaking_interrupt_min_duration_ms`: minimum transcript-backed speech
  duration during assistant playback.
- `speaking_interrupt_min_words`: minimum non-keyword user words needed before a
  mid-playback interruption can cancel TTS.
- `self_echo_min_words` and `self_echo_min_overlap`: how much partial transcript
  text must match active assistant text before Vox rejects it as likely self-echo.

## Transports

### RTC Session Control

Vox can create short-lived RTC session bindings for browser WebRTC media plus a
developer-owned control channel. The browser sends microphone audio to Vox over
WebRTC and receives assistant audio over WebRTC. The developer backend attaches
to a control stream to configure the conversation and stream assistant text into
Vox.

RTC sessions can also carry arbitrary JSON application events over a WebRTC data
channel. Vox relays those JSON payloads between the browser data channel and the
developer control stream without imposing an application schema.

Application backends create a session with their ISIS credential. The ISIS
proxy in front of Vox forwards the caller as the signed `x-isis-assertion`
header, and the caller needs the `vox:converse` scope:

```http
POST /v1/rtc/sessions
```

Response:

```json
{
  "session_id": "rtc_...",
  "expires_at": "2026-05-08T12:34:56+00:00",
  "attach_ttl_seconds": 120,
  "ice_servers": [
    {
      "urls": ["stun:turn.example.com:3478"]
    },
    {
      "urls": ["turn:turn.example.com:3478?transport=udp", "turns:turn.example.com:5349"],
      "username": "1760000000:<subject>",
      "credential": "<short-lived credential>"
    }
  ]
}
```

The TURN username is `<expiry>:<subject>` and the credential lasts 24
hours from issuance. The session identifier routes the connection. Only
the caller that created the session can attach to it, over one control
transport.

All PondSocket clients offer `vox.v1`. Application backends also send an
ISIS Bearer credential on the upgrade. For a browser, the backend issues a one-time ISIS socket credential
using the same service identity that created the session. The browser
offers `vox.v1` and `isis.socket.<socket_token>` as WebSocket subprotocols.
The gateway forwards the verified service assertion and Vox selects
`vox.v1`. See [the browser setup](rust-audio-api.md#browser-conversation).

```text
/v1/socket channel /rtc/{session_id}
```

The first SDP offer, every browser ICE candidate, explicit browser
end-of-candidates, the answer, every Vox ICE candidate, and explicit Vox
end-of-candidates all travel on this same channel. The answer is emitted before
Vox finishes gathering candidates. Candidates that arrive before their remote
description are buffered in order. ICE restart uses another `rtc.offer` with
`restart: true` on the same control channel.

Pre-negotiation buffering is bounded. Vox accepts at most 256 remote ICE
candidates before the matching offer. Backend-to-browser application events
waiting for the data channel are limited to 128 events and 262144 encoded
bytes. Exceeding either limit rejects the command instead of growing session
memory. Every generated negotiation carries a generation number; candidates,
completion markers, descriptions, media callbacks, and close callbacks from an
older generation are ignored after a restart.

### Data-channel call control and rescue

The browser example opens a dedicated setup WebSocket and negotiates the
`vox-control` data channel. After both WebRTC and that channel connect, Vox
sends `rtc.control.ready` on both transports and closes the setup WebSocket.
Each notification carries the offer's `generation` if supplied. Process the
first matching ready event once. Ignore duplicates, older generations and
ready events from a retained peer during replacement. Audio continues on
the established peer. The data channel carries commands and events as
`{"control":true,"event":"rtc.close","payload":{}}` envelopes. Use it for
hang-up, conversation commands, late ICE candidates, and `rtc.offer` and
`rtc.answer` exchanges while the channel is available. Application data
messages keep their existing `event` and `payload` envelope.

For an in-band ICE restart, offer a replacement `RTCPeerConnection` with
`restart: true` and a higher generation. The original data channel carries
the replacement's offer, answer, and ICE candidates. The pinned ICE stack
clears the selected candidate pair while applying a same-peer restart, so
it cannot deliver the answer over that peer's data channel. Vox keeps the
original media running until the replacement connects and receives
`rtc.control.ready`. If the replacement fails while the original path is
working, Vox returns control to that path. If the original path fails during
replacement, Vox abandons the replacement and opens the rescue window immediately.

If ICE or the data channel fails, Vox keeps the call open for a 15-second
rescue window. Vox and the browser example allow one second for a transient ICE disconnect on
an established path, including the original path during replacement. ICE failure
or closure triggers recovery immediately. The browser requests a fresh ISIS
socket credential from its application backend and joins `/rtc/{session_id}`
on a new WebSocket. Only the original ISIS subject may join. The browser
example sends `{"session_id":"rtc_..."}` to its same-origin application backend
on each attempt. The backend authorizes the session and returns a fresh
`socket_token`.

A successful join replaces the grace clock with a separate 15-second
restart deadline. Subsequent attempts share that deadline. Vox does not replay
WebSocket events emitted before the rescue socket acknowledges its join. Send a new offer
on the existing peer with `restart: true` and a higher generation. If the
data channel closed, create a replacement `vox-control` channel on that peer.
Vox sends `rtc.control.ready` and closes the rescue socket after the ICE path
and data channel are ready. If the setup or rescue socket closes after
the answer but before readiness, retry with a fresh socket credential for
the same call. A setup socket lost before the first offer requires a new
session. The browser rejoins before waiting for pending WebRTC operations
on the same peer. Those operations and the ICE restart share the restart
deadline. If the grace or restart deadline expires, Vox ends the call.
A hang-up received over the data channel can end the call
throughout the grace period.

PCM conversations and RTC clients using the existing `vox-events` data
channel keep their PondSocket control connection.

After signaling, the channel also accepts `session.update`, `response.start`,
`response.delta`, `response.commit`, `response.cancel`, and `client.event`. It
emits the conversation events plus `browser.event` for browser data-channel
payloads. It never emits `response.audio.delta`; assistant audio belongs on the
direct WebRTC media path.

When the conversation is busy, Vox holds up to 16 more commands in arrival
order. A command that cannot enter the conversation within two seconds expires.
Vox reports expiry or a full queue with a recoverable conversation `error`
(`command_failed`) on the live control path, including after handoff. Hang-up, negotiation, ICE and
channel events continue while commands wait.

### Browser-native events

Vox also forwards a curated subset of conversation events directly to the
browser data channel, so a browser client can render captions, state
indicators, and barge-in feedback without a hand-built backend relay. Each is
delivered as a data-channel message `{"event": "<wire type>", "payload": {...}}`
where `<wire type>` and payload match the control-stream event minus `type`:

- `turn.state_changed`
- `input_audio_buffer.speech_started` / `input_audio_buffer.speech_stopped`
- `conversation.item.input_audio_transcription.delta` and `.completed`
- `interruption.detected` / `interruption.false_positive`
- `response.created` / `response.done` / `response.cancelled`
- `response.audio.suspend` / `response.audio.resume` — reversibly silence and
  restore candidate-owned playback without consuming buffered media
- `response.audio.clear` — mute or duck local playback immediately; in-flight
  RTP plus the jitter buffer can otherwise play 100-300 ms of stale assistant
  audio after a barge-in

`response.audio.delta` is never forwarded; assistant audio stays on the media
path. Forwarding only happens while the data channel is open (missed events are
not buffered). Disable it by creating the session with
`POST /v1/rtc/sessions {"browser_events": false}`.

Native systems use the equivalent gRPC transport instead:

```text
RtcService.CreateSession(RtcCreateSessionRequest) returns (RtcSessionBootstrap)
RtcService.Control(stream RtcControlClientMessage) returns (stream RtcControlServerMessage)
```

Expected gRPC control startup:

1. Open the bidi gRPC stream.
2. Send `RtcControlAttach { session_id }` as the first message.
3. Wait for `rtc_session_attached`.
4. Send the SDP offer and trickled candidates, including explicit completion.
5. Apply the answer and trickled Vox candidates in order.
6. Send `session_update`.
7. Drive `response_start`, `response_delta`, `response_commit`, and
   `response_cancel` the same way as the PondSocket control stream.
8. Use `RtcClientEvent.event` plus `RtcClientEvent.payload_json` for
   application events that should be relayed to the browser data channel.

The RTC gRPC control stream is backend-facing. It is not intended to replace
browser WebRTC media, and it is not a browser-native transport.

PondSocket and gRPC are complete, mutually exclusive transports for a session.
Do not create a session over one transport and attach its control plane over the
other. Vox deliberately has no direct HTTP offer, candidate, or SSE signaling
routes.

Optional data channel:

- The browser may create a reliable ordered WebRTC data channel such as
  `vox-events`.
- Backend to browser:
  - PondSocket control: send
    `{ "type": "client.event", "event": "<name>", "payload": <any JSON> }`
  - gRPC control: send
    `RtcClientEvent { event: "<name>", payload_json: "<valid JSON>" }`
- Browser to backend:
  - Browser sends JSON text shaped as
    `{ "event": "<name>", "payload": <any JSON> }` on the WebRTC data channel.
  - Vox relays that message to the control stream as `browser.event`
    (PondSocket) or `RtcClientEvent` (gRPC).
- Vox does not define the meaning of `event` names or payload contents. It only
  requires the transport envelope.

RTC diagnostics:

- Browser clients may send `rtc.stats` over the WebRTC data channel using the
  normal browser-to-backend data event envelope. Vox relays it as `browser.event`
  so application backends can correlate browser WebRTC health with Vox-side turn
  timing. Vox treats `rtc.stats` as application telemetry and does not use it for
  VAD, EOU, interruption, or TTS scheduling.

ICE servers are configured with environment variables:

```text
VOX_RTC_STUN_URLS=stun:turn.horus:3478
VOX_RTC_TURN_URLS=turn:turn.horus:3478?transport=udp,turns:turn.horus:5349
VOX_RTC_TURN_SECRET=<coturn static-auth-secret>
```

Rust Vox issues TURN credentials valid for 24 hours and refuses the retired
`VOX_RTC_TURN_CREDENTIAL_TTL_SECONDS` setting at startup.

For local-only use, leave these unset and Vox returns `ice_servers: []`.

If a browser app is served from a different origin than Vox, enable CORS
explicitly:

```text
VOX_CORS_ORIGINS=http://localhost:8000,https://your-app.example.com
```

A minimal native browser client is available at
`examples/rtc-browser-client/`. It uses browser WebRTC APIs directly; no npm
RTC client package is required. Serve the folder over HTTP(S), because module
scripts do not load from `file://`: run `python3 -m http.server 8000` from
inside it to match the `VOX_CORS_ORIGINS` example above.

### PondSocket

Connect to the Vox PondSocket gateway and join:

```text
/v1/socket channel /conversation/{session_id}
```

Use the same ISIS upgrade with scope `vox:converse`. A PCM conversation
creates no RTC session. Its `{session_id}` can be any id of up to 128
bytes that the caller is not already using. Client events use the same
conversation event names. Audio payloads are base64-encoded PCM16.

### gRPC

Use bidi streaming RPC:

```text
ConversationService.Converse(stream ConverseClientMessage) returns (stream ConverseServerMessage)
```

The gRPC fields mirror the conversation event names. For example,
`response.audio.delta` maps to gRPC `audio_delta`.

#### Rust: opt-in preparation before the final transcript

An agent can request `session_update.turn_previews` and must verify
`session_created.turn_previews` before using this feature. Python Vox rejects
requests for turn previews. Existing sessions do not receive preview events.
On PondSocket use `session.update.session.turn_previews` and inspect
`session.created.session.turn_previews`. The control channel carries
`turn.preview` and `turn.preview.revoked`; the browser data channel does not
receive draft transcripts.

`turn_preview` carries a transcript snapshot and a session-scoped `preview_id`.
It is a separate event from caption deltas and is not a completed user turn.
Rust Vox can emit it when the existing decode finishes during a pause and
processed audio still leaves the turn open. A decode ready to commit goes
straight to final instead. This does not change the turn-release policy.
It does not preview an unfinished assistant interruption
or a user turn assembled across long-audio rollover windows. It can omit a
preview under backpressure; the final transcript still follows the normal path.

A consumer can start one cancellable draft from the preview. It must not send
the draft to TTS, write history, or execute tools. `turn_preview_revoked`
invalidates the named draft when speech resumes, and closing the stream
invalidates all unfinished work. Ignore any result that arrives after revocation.
Only `transcript_done` authorizes acting on the turn. Reuse a draft only if its
ID and exact text match that final; otherwise cancel it and prepare from the
final text. The final's preview ID is absent when there is no eligible draft.

Rust Vox accepts every Python turn profile and alias, the `livekit`, `livekit-eou`
and `eou` detector names, and the numeric turn policy on every transport. It always
ends turns with Smart Turn and does not apply the numeric policy fields; only
`allow_interrupt_while_speaking` and `partial_interrupts` take effect.
`session.created` reports the canonical profile, `smart-turn` as the detector and
only the policy values in effect, so it is authoritative. The `ten` detector and
unknown profiles are rejected. The old browser Parakeet and Kokoro ONNX model IDs
also map to the bundled Rust engines. This is a wire migration, not a claim of
identical endpoint decisions.

A `session.update` that names an unknown model, voice, profile or detector is
answered with a recoverable `error` (`command_invalid`); the session stays open
and waits for a corrected `session.update`. On WebSocket and RTC sessions,
conversation commands sent before the session is configured get the same error,
with the command's `generation_id`, and audio sent before then is dropped. gRPC
`Converse`, as in Python, requires `session_update` as its first message and ends
the call otherwise.
`rtc.signaling_error` carries `code`, `message`, `recoverable` and the
negotiation `generation`. The code is `session_failed`, with `recoverable:
false`, when the session ends or has already closed, since no retry can reach
it;
`command_invalid` when the client must correct its request (a malformed offer
or candidate, or a stale negotiation generation), and `command_failed` when
the server could not carry out a valid one (peer setup, ICE configuration, a
negotiation timeout or a full queue); the session stays open after either.
A PondSocket control command the server cannot deliver to the session is
answered with an `error` reply coded the same way: `session_failed` when the
session has closed, otherwise one of the two recoverable codes.
Without a speech-context analyzer, a session that asks for speech context still
opens; each final transcript then carries the failed payload with `speaker` and
`sounds` unavailable, as Python does. An empty `response.delta` is rejected as
in Python, and a burst of deltas is queued without loss up to the 64 KiB reply
limit. An attached RTC session waits for the client's offer without a deadline;
the 30-second connection deadline starts at each offer.

## Internal Transport Boundary

PondSocket and gRPC are wire adapters over the same conversation runtime. They
do not implement VAD, STT, EOU, turn state, interruption, response streaming,
or TTS behavior independently.

The internal flow is:

```text
JSON/base64 or protobuf/raw bytes
  -> transport decoder
  -> typed ConversationCommand
  -> ConversationRuntime
  -> ConversationOrchestrator
  -> typed ConvEvent
  -> transport encoder
```

The shared pieces are:

- `operations/conversation_commands.py`: canonical typed commands.
- `operations/conversation_runtime.py`: command dispatch, event pumping, end of
  input, background-task ownership, and exactly-once close.
- `operations/conversation.py`: the transport-neutral orchestrator and canonical
  events.

Transport adapters retain only their unavoidable responsibilities:

| Concern | PondSocket | gRPC |
| --- | --- | --- |
| Connection | channel join/leave and replies | bidi stream and status lifecycle |
| Input framing | event name plus JSON payload | protobuf oneof |
| Input audio | decode base64 PCM16 once | use protobuf bytes directly |
| Output audio | encode canonical PCM16 as base64 | assign canonical PCM16 bytes directly |
| Output framing | event name plus JSON payload | protobuf message |

Canonical audio is always raw PCM16 bytes inside Vox. Base64 exists only at the
PondSocket JSON boundary. RTC control uses the same runtime, while RTC attachment,
browser data-channel relaying, and WebRTC media output remain RTC-specific.

## Startup

1. Join the PondSocket channel or open the gRPC stream.
2. Send `session.update` / `session_update`.
3. Wait for `session.created` / `session_created`.
4. Start sending user audio with `input_audio_buffer.append` / `audio_append`.

Example session update:

```json
{
  "type": "session.update",
  "session": {
    "stt_model": "parakeet-stt:tdt-0.6b-v3",
    "tts_model": "kokoro-tts:v1.0",
    "voice": "af_heart",
    "language": "en",
    "sample_rate": 16000,
    "vad_backend": "silero",
    "turn_detector": "livekit",
    "include_word_timestamps": false,
    "turn_policy": {
      "allow_interrupt_while_speaking": true,
      "min_interrupt_duration_ms": 250,
      "max_endpointing_delay_ms": 3000,
      "false_interruption_timeout_ms": 2000,
      "min_interrupt_words": 0,
      "partial_interrupts": true,
      "dynamic_endpointing": true,
      "min_endpointing_delay_ms": 400,
      "speaking_interrupt_min_duration_ms": 500,
      "speaking_interrupt_min_words": 2,
      "self_echo_min_words": 3,
      "self_echo_min_overlap": 0.7,
      "aec_warmup_ms": 750,
      "backchannel_end_cooldown_ms": 1500,
      "vad_min_silence_ms": 1000
    }
  }
}
```

`include_word_timestamps` (default `false`) asks the STT adapter for word-level
timings on final transcripts; when enabled, `words` appears on
`conversation.item.input_audio_transcription.completed`.

`vad_min_silence_ms` controls how much trailing silence the VAD requires before
declaring end of speech. It is the dominant fixed contributor to endpointing
latency; profiles tune it (`headset` 600, `browser_default` 800, `noisy_room`
1200, otherwise 1000).

Endpointing is EOU-aware. Scores below the completion threshold wait between
1000 and 1200 milliseconds according to incompletion confidence. Scores between
the completion threshold and 0.85 interpolate down from that uncertain-turn
allowance. Scores at or above 0.85 preserve the low-latency path, shrinking the
650 millisecond continuation wait toward `min_endpointing_delay_ms`. Missing EOU
scores use the 650 millisecond fallback. Every result remains bounded by
`max_endpointing_delay_ms`, and observed continuation pauses can increase the
allowance when `dynamic_endpointing` is enabled.

The policy and its recorded-speech comparison with `v0.2.94` are documented in
[`endpointing-benchmark.md`](endpointing-benchmark.md).

`vad_backend` defaults to `silero`, which runs the Silero VAD model on
onnxruntime — no PyTorch dependency and no runtime model download (the model
ships with the package). `ten-vad` is an experimental alternative that needs
the optional `ten-vad` package and should be tested against your own audio
before use.

`turn_detector` defaults to `livekit`, Vox's lightweight semantic EOU detector.
Experimental values such as `ten-turn` are intended for benchmarking heavier
semantic models, not for low-resource default deployments.

### Session Update Compatibility Fields

The canonical JSON fields for `session.update` are `stt_model`, `tts_model`,
`turn_profile`, `vad_backend`, and `turn_detector`.

For OpenAI Realtime-style clients and older Vox clients, the JSON parser also
accepts these explicit compatibility fields:

- `input_audio_transcription.model` for `stt_model`
- `output_audio_generation.model` for `tts_model`
- `profile` for `turn_profile`
- `vad` for `vad_backend`
- `eou_model` for `turn_detector`

A nonempty canonical string wins over its compatibility alias. On Rust,
`null` and empty strings fall through, and malformed canonical model or
selector types are rejected. For models, a nested compatibility value is
preferred to the flat dotted spelling. A `turn_policy` object wins over a
`policy` object; the two are not merged. Only an object-valued `session` is
treated as an envelope. gRPC uses the canonical protobuf fields only.

## Turn Profiles

Vox now supports server-owned turn profiles so callers can choose an acoustic
mode without copying threshold bundles into every client.

Supported profile names:

- `default`
- `browser_default`
- `headset`
- `speakerphone`
- `noisy_room`

Aliases accepted by the API:

- `browser` -> `browser_default`
- `web` -> `browser_default`
- `headphones` -> `headset`
- `speaker` -> `speakerphone`
- `loudspeaker` -> `speakerphone`
- `noisy` -> `noisy_room`

Use `turn_profile` on `session.update` / `session_update`:

```json
{
  "type": "session.update",
  "session": {
    "stt_model": "parakeet-stt:tdt-0.6b-v3",
    "tts_model": "kokoro-tts:v1.0",
    "voice": "af_heart",
    "turn_profile": "speakerphone"
  }
}
```

The returned `session.created` / `session_created` event includes the
canonical `turn_profile` name and a `turn_policy` carrying only the interruption
switches the runtime applies; the numeric policy is accepted but not applied.

Recommended usage:

- choose a profile first
- only send `turn_policy` overrides when you have a concrete reason to diverge
- prefer `browser_default` for generic browser/WebRTC clients
- prefer `headset` when speaker leakage is minimal
- prefer `speakerphone` for loudspeaker tests and open-air playback
- prefer `noisy_room` when false starts are more expensive than a little extra
  interruption latency

Example audio append:

```json
{
  "type": "input_audio_buffer.append",
  "audio": "<base64 pcm16>",
  "sample_rate": 16000
}
```

## Producing Assistant Speech

When the client decides the assistant should speak:

1. Send `response.start` if you want an explicit response boundary.
2. Send one or more `response.delta` messages with text.
3. Send `response.commit` when no more text is coming.
4. Play `response.audio.delta` chunks as they arrive.
5. Treat `response.done` as the end of the TTS response.

Minimal PondSocket event sequence:

```json
{"type":"response.start"}
{"type":"response.delta","delta":"Hello. How can I help?"}
{"type":"response.commit"}
```

Vox may begin TTS before `response.commit` when text reaches a good chunk boundary. Do not assume audio only starts after commit.

### Response-Scoped Output

`response.start` accepts an optional `output` object:

```json
{
  "type": "response.start",
  "generation_id": "gen-42",
  "output": {
    "model": "chatterbox-tts-turbo:0.1.7",
    "voice": "reference",
    "language": "en",
    "speed": 0.9,
    "params": {"max_new_tokens": 512, "repetition_penalty": 1.3}
  }
}
```

Every field is optional. Omitted `model`, `voice`, and `language` fields inherit
the session configuration; `speed` defaults to `1.0`; and `params` defaults to
an empty object. Omitting `output` preserves the session-configured behavior.
Vox resolves the object once when the response starts, uses that immutable
selection for the entire response, and returns the effective object in
`response.created`. The selected model must already be installed. Voice and
adapter-specific parameter validation belongs to the selected TTS adapter.
Changing response output does not renegotiate WebRTC.

The effective response output includes `params` even when empty. The language
on `session.created` and final transcripts is the configured conversation
language (default `en`), not a language detected from the audio or overridden
for an individual reply.

Rust accepts Python's Chatterbox Turbo `params`: `max_new_tokens` (integer,
1–4096, default 1024) and `repetition_penalty` (number, 0.01–10, default 1.2).
Any other key, or any key for Kokoro, is rejected; the effective output echoes
the values that were set. When a Rust reply selects a different
TTS model, omitted voice and language use that model's defaults rather than the
session's voice and language. The effective output reports the selected TTS
language; for Chatterbox Turbo it is `en`.

### Generation Correlation

`response.start`, `response.delta`, `response.commit`, and `response.cancel`
accept an optional caller-chosen `generation_id` (gRPC: the `generation_id`
field on the matching command messages). When supplied:

- `response.created` is the positive start acknowledgement and echoes the
  caller's `generation_id`.
- A rejected start emits a typed `error` event carrying the same
  `generation_id`.
- Response lifecycle events (`response.committed`, `response.done`,
  `response.cancelled`, `response.audio.suspend`, `response.audio.resume`,
  `response.audio.clear`, `interruption.detected`,
  `interruption.false_positive`) carry `generation_id` alongside `response_id`
  when it is known.
- `response.delta`/`response.commit` for a generation that is no longer active
  fail with a `response_stale_generation` error instead of silently writing
  into a newer response.

Recommended SDK flow: after sending `response.start`, gate delta pumping on the
matching `response.created` (or abort on the correlated recoverable error)
instead of fire-and-forget.

Commands without `generation_id` behave exactly as before, and events then omit
the field (gRPC: empty string).

For PondSocket reply commands, look in the nested `response` object before
the root. Null text or generation values fall through. Within each object,
`generation_id` takes precedence over `generationId`. An explicit nested
`output: null` means no override, and `allow_interruptions: null` means false;
neither takes its value from the root. Use root-level
`supersedes_generation_id` for replacement lineage.

### Atomic assistant supersession

An agent that discovers a material error in its current spoken response may
replace it without fabricating microphone speech. Send `response.start` with a
new `generation_id` and `supersedes_generation_id` equal to the exact active
generation:

```json
{
  "type": "response.start",
  "generation_id": "gen-corrected",
  "supersedes_generation_id": "gen-original"
}
```

Vox serializes this as one ownership transition. It validates the old
generation, clears its queued and playing audio, terminalizes it with
`reason: "superseded"`, and creates the replacement before accepting replacement
deltas. It bypasses VAD, EOU, and interruption classification. If user speech
has already become active, the command is rejected with
`response_rejected_user_speech`; the user wins the race and the active response
is not cleared by the rejected supersede. A stale old generation is rejected
with `response_stale_generation`.

The old response emits `response.audio.clear` and `response.cancelled` with
`superseded_by_generation_id`. The replacement `response.created` carries
`supersedes_generation_id`. Consumers must treat this lineage as one user turn:
do not abort the replacement or synthesize a new user message when the old
generation reports `reason: "superseded"`.

`response.spoken_text.resolved` for the old response runs outside the immediate
clear path. Persist its conservative spoken prefix before the replacement
attempt in history. The replacement may begin streaming before that resolver
finishes. Python permits at most two concurrent background spoken-prefix
resolutions per session. Rust permits one decode across the shared recognizer
and falls back to the completed-span prefix when the decoder is busy.

SDKs expose this through `supersedeResponseAndWait`,
`supersede_response_and_wait`, or `SupersedeResponseAndWait`, depending on the
language. The existing `response.replace_text` command remains a complete-text
compatibility API; generation-aware streaming agents should use atomic
supersession.

```json
{"type":"response.start","generation_id":"gen-42"}
{"type":"response.delta","delta":"Hello.","generation_id":"gen-42"}
{"type":"response.commit","generation_id":"gen-42"}
```

## Client Playback Rules

Maintain an output playback queue for `response.audio.delta`.

When `response.audio.delta` / `audio_delta` arrives:

1. Decode the PCM16 audio.
2. Enqueue it for playback.
3. Use the provided `sample_rate`.

When `response.audio.clear` / `audio_clear` arrives:

1. Stop current assistant audio immediately.
2. Drop all queued assistant audio.
3. Do not replay previously received audio for the cancelled response.
4. If `reason` is `superseded`, keep the same user turn alive and correlate the
   replacement through `superseded_by_generation_id`.

When `response.audio.suspend` / `audio_suspend` arrives:

1. Output silence immediately without consuming the current frame or queue.
2. Preserve the media stream and all buffered audio.
3. Store `candidate_id` as the suspension owner.

When `response.audio.resume` / `audio_resume` arrives, resume only if its
`candidate_id` matches the suspension owner. Ignore stale resumes.

When `response.cancelled` / `response_cancelled` arrives:

1. Mark the current assistant response as cancelled.
2. Stop any LLM text generation still feeding Vox.
3. Expect no more useful audio for that response.

For `reason: "superseded"`, stop only the old generation. Do not stop the model
stream or replacement generation identified by `superseded_by_generation_id`.

When `response.spoken_text.resolved` / `response_spoken_text` arrives, persist
`spoken_text` as the canonical assistant history for the cancelled response.
It is emitted after cancellation bookkeeping and before Vox releases the
interrupting user's final transcript. It never delays `response.audio.clear`.
Rust does not wait for partial-span recognition at the final-transcript
boundary: if it is not already ready, it emits the completed-span prefix
and does not revise it later.

`response.audio.clear` is the immediate playback instruction. `response.cancelled` is the response lifecycle instruction. Handle both.

## Speaking Interruption Contract

When assistant TTS is active, treat microphone activity as a two-stage
interruption check, not as an immediate cancel.

### 1. Candidate interruption

When Vox is in `speaking` and receives `input_audio_buffer.speech_started`, that
means "possible interruption", not "confirmed interruption".

Client rules:

- Do not clear or discard playback on `input_audio_buffer.speech_started` alone.
- A browser may immediately duck playback volume for feedback, but ducking is
  temporary and must not discard queued audio.
- Do not drop queued audio on `input_audio_buffer.speech_stopped` alone.
- Apply `response.audio.suspend` immediately when Vox acquires a candidate
  playout lease. Output silence but retain the queue.
- Apply only a matching `response.audio.resume`; `response.audio.clear` remains
  the destructive confirmed-interruption command.

Vox internally gives each VAD utterance an interruption-candidate identity.
Partials, the final transcript, speech-stop state, acoustic evidence, and the
confirmation timer must match that identity; delayed events from an older
candidate cannot confirm a newer one. The same `candidate_id` is carried by
`response.audio.suspend` and `response.audio.resume`, so an older candidate
cannot release a newer suspension.

The default detector returns one of four outcomes:

- `DEFER`: evidence is incomplete; keep the candidate and its reversible
  playout suspension.
- `PROVISIONAL_REJECT`: the evidence deadline elapsed, but a matching late STT
  result may still make the decision authoritative; release the suspension.
- `CONFIRM`: cancel TTS and clear queued RTC audio.
- `REJECT`: discard the candidate without changing the active response.

Confirmation combines content-independent evidence: VAD duration, cumulative
stable partials, final transcript duration and word count, EOU probability,
speech-like acoustic features, output/self-echo correlation, AEC warm-up, and
whether speech has stopped. A final transcript is not sufficient on its own,
and the default policy does not give special meaning to words such as "stop"
or "wait". Natural single-word interruptions remain valid when acoustic,
partial-stability, or EOU evidence supports them.

Each candidate arms exactly one onset-based evidence deadline at
`false_interruption_timeout_ms`; repeated VAD events for the same candidate do
not slide it. Future TTS audio is held, RTC emits silence without draining its
queue, and browser playback is muted while evidence is pending. A supported
partial or final transcript can confirm before the deadline. If no supporting
transcript has arrived by expiry, the detector provisionally rejects the
candidate and ends its timer, while preserving identity for a matching final
already being decoded. An empty final or a speech stop that expects no
transcript is terminal. Acoustic evidence may support a non-empty final
transcript, but it cannot cancel a response by itself. Starting or replacing an
assistant response clears any older candidate, so a delayed final cannot cancel
the new response.

`min_interrupt_duration_ms` remains accepted for wire compatibility but is a
deprecated no-op in the default detector. The custom classifier
`confirm_window_ms` hook is likewise no longer called. Transcript-backed
interruption timing is governed by `speaking_interrupt_min_duration_ms`,
partial/final STT arrival, and the single false-interruption deadline.

Acoustic analysis is bounded to the most recent 1200 ms. The detector still
uses the complete VAD and transcript durations, but long utterances do not make
the synchronous speech-likeness check progressively more expensive.

Run the deterministic regression corpus with:

```console
uv run python scripts/benchmark_interruptions.py
```

The command exits non-zero if detector false-positive reduction, recall,
evidence timing, category coverage, or configured STT cadence violates its
acceptance thresholds. It does not simulate RTC or browser buffers and must not
be reported as physical time-to-quietness; the candidate playout regressions
cover those ownership and queue-preservation contracts directly.

### 2. Rejected candidate / false positive

If Vox decides the speech candidate was echo, leakage from loudspeakers, a short
backchannel, or other non-interrupting audio, it emits
`interruption.false_positive`.

Client rules:

- Do not cancel the active response.
- Resume only through the matching `response.audio.resume`, or release local
  suspension when a terminal clear/cancel/done event invalidates the response.
- Do not start a new assistant turn from this event.

### 3. Confirmed interruption

`response.audio.clear` is the authoritative playback-stop command for a real
barge-in.

Client rules:

- Stop current assistant playback immediately.
- Drop all queued audio for that `response_id`.
- Ignore any stale audio chunks for that cleared response.
- Treat `interruption.detected`, `response.cancelled`, and later state changes as
  lifecycle/state updates. They are not a substitute for `response.audio.clear`.

The ordering of `response.audio.clear`, `interruption.detected`,
`response.cancelled`, and nearby `turn.state_changed` events is not the client
contract. The contract is that `response.audio.clear` is the playback stop
signal.

### 4. Post-interrupt handoff

After a confirmed interruption, wait for the user transcript and
`turn.state_changed: thinking` before starting the next assistant response.

## Server Events

### `session.created`

The session is configured and ready. Start sending audio only after this event.

### `input_audio_buffer.speech_started`

VAD detected user speech.

Client behavior:

- Show listening/user-speaking UI.
- If assistant audio is playing, treat this as a candidate interruption only.
- Wait for `response.audio.suspend` before changing authoritative playback
  state.
- Do not locally cancel assistant audio on this event alone. Vox may classify it as a cough or backchannel.

### `input_audio_buffer.speech_stopped`

VAD detected that user speech stopped.

Client behavior:

- Show that user speech ended.
- Keep waiting for transcript and turn state events.

### `conversation.item.input_audio_transcription.delta`

An interim transcript fragment for in-progress user speech. Emitted while the
user is still speaking, roughly every partial stride (~700 ms), carrying only
newly confirmed words.

Payload includes:

- `delta`: the newly confirmed text fragment
- `start_ms`, `end_ms`

Client behavior:

- Append `delta` fragments to build a live caption of the current user turn.
- Reset the caption on the next `conversation.item.input_audio_transcription.completed`,
  which remains the authoritative final text.
- Partials require `partial_interrupts` (on by default); when disabled no delta
  events are produced by the default detector.

### `conversation.item.input_audio_transcription.completed`

STT completed for a user speech segment.

Payload includes:

- `transcript`
- `language`
- `start_ms`
- `end_ms`
- optional `eou_probability`
- optional `entities`, `topics`, `words`

Client behavior:

- Display or store the final user transcript.
- Use `eou_probability` as metadata only. The Rust live conversation path reports the score but does not shorten its pause guard based on the score.
- An empty `language` means the recognizer did not report a language; it does not mean English.

### `turn.eou.predicted`

The semantic turn detector scored whether the user appears done.

Payload includes:

- `probability`
- `threshold`
- `decision`: `complete` or `incomplete`
- `action`: `commit` or `wait`
- `delay_ms`
- `turn_detector`
- `start_ms`, `end_ms`

Client behavior:

- Treat this as observability for turn timing, not as a separate command.
- Use it for debugging/benchmarks when Vox commits too early or waits too long.
- Start assistant generation from `turn.state_changed: thinking`, not from this event alone.

### `turn.state_changed`

The turn state changed.

States:

- `idle`: no active user speech or assistant speech.
- `listening`: user is speaking or Vox is waiting for possible continuation.
- `thinking`: user turn ended; client/agent should produce assistant text.
- `speaking`: TTS audio is being emitted.
- `paused`: legacy state retained for wire compatibility; the default detector
  no longer enters it for an unconfirmed interruption candidate.
- `interrupted`: barge-in confirmed; assistant speech was cancelled.

Client behavior:

- On `thinking`: start or continue LLM generation and send response text to Vox.
- On `speaking`: show assistant-speaking UI.
- On legacy `paused`: do not clear playback locally; wait for authoritative
  clear/cancel events.
- On `interrupted`: treat the assistant response as interrupted and prepare for a new user turn.

### `response.created`

Vox accepted a new assistant response stream. This is the positive
acknowledgement of `response.start`.

Payload includes:

- `response_id`
- optional `generation_id`, echoing the caller's `response.start`
  `generation_id`
- `output`, containing the immutable effective `model`, optional `voice`,
  `language`, `speed`, and `params` for this response

Client behavior:

- Associate later audio and lifecycle events with this response.
- Store the `response_id`. Newer Vox events include this ID on response audio, clear, commit, cancel, and done events.
- If you sent a `generation_id`, treat this event as the go-ahead to pump
  deltas for that generation.

### `response.committed`

Vox received the response commit marker.

Client behavior:

- Stop sending text deltas for this response.
- Keep playing audio until `response.done`, `response.cancelled`, or `response.audio.clear`.

### `response.audio.delta`

Assistant audio chunk.

Payload:

- PondSocket: base64 `audio`, `sample_rate`, `audio_format`
- gRPC: raw PCM bytes and `sample_rate`
- Newer Vox versions also include `response_id` and monotonic per-response `sequence`.

Client behavior:

- Enqueue for playback unless the response was already cancelled.
- Drop duplicate or stale chunks if their `response_id` no longer matches the active response.
- Preserve chunk order by `sequence` when your playback layer can reorder frames.

### `response.audio.clear`

Confirmed interruption playback-clear signal.

Client behavior:

- Stop current playback immediately.
- Clear all queued assistant audio.
- Treat any already-buffered audio for the current response as invalid.
- Apply this to the matching `response_id` when present.

### `response.audio.suspend`

Reversible candidate playout suspension.

Payload:

- `response_id`
- `candidate_id`
- optional `generation_id`

Client behavior:

- Output silence immediately without pausing or replacing the media stream.
- Preserve current and queued assistant audio.
- Replace the suspension owner only when a newer suspend arrives.

### `response.audio.resume`

Releases a reversible candidate suspension.

Client behavior:

- Resume only when `candidate_id` matches the active suspension owner.
- Continue the original response and its preserved queue.
- Ignore stale resumes.

### `interruption.detected`

Vox confirmed that user speech during assistant speech is a real barge-in.

Payload includes:

- `response_id`
- `vad_active_ms`
- optional `partial_transcript`
- `reason`: the evidence path that confirmed the candidate, such as
  `stable_partial`, `supported_final_transcript`,
  or `supported_single_word_final`

Client behavior:

- Expect `response.audio.clear` and `response.cancelled` around this event.
- Do not rely on event ordering here; `response.audio.clear` remains the
  playback-stop command.
- Stop upstream LLM generation for that response if it is still producing deltas.

### `interruption.false_positive`

Vox rejected a possible barge-in as a false interruption or backchannel.

Payload includes:

- `response_id`
- `vad_active_ms`
- optional `partial_transcript`
- `reason`: why the candidate was rejected, such as `no_transcript_timeout`,
  `self_echo_transcript`, `no_transcript`, `empty_final`,
  `isolated_low_eou_final`, `isolated_final_without_support`,
  `final_transcript_without_support`, `insufficient_final_evidence`, or
  `classifier_error`

Client behavior:

- Do not cancel the assistant response.
- Continue or resume playback as normal.
- Treat this as a rejected interruption candidate, not as an error.

### `response.cancelled`

The assistant response was cancelled, usually because of a confirmed barge-in or explicit client cancel.

Client behavior:

- Mark the response cancelled.
- Stop feeding more response text.
- Pair this with `response.audio.clear` for playback cleanup when present.

### `response.spoken_text.resolved`

The conservative prefix of generated assistant text that Vox can prove reached
server-observed RTC playout before cancellation. It does not attest to
sound physically played on the user's device.

Payload:

- `response_id`: cancelled response identity
- `generation_id`: generation identity when supplied by the client
- `spoken_text`: source-text prefix safe to persist as assistant history
- `partial_status`: `not_needed`, `matched`, `partial_omitted`,
  `resolver_failed`, or `playout_unavailable`
- `played_audio_ms`: captured duration of the partially played synthesis span

Completed synthesis spans are accepted only after all their PCM was observed at
RTC playout. Vox transcribes only the partially played final span and
matches that result against the known generated source. Rust conservatively
omits the last matching word and stops at the first mismatch. Raw ASR text is never
inserted into `spoken_text`. If matching is uncertain or resolution fails, Vox
omits the uncertain partial span and returns only earlier proven spans.

`playout_unavailable` means the transport does not report actual playout. In
that case `spoken_text` is empty rather than pretending that emitted or
synthesized audio was heard.

### `response.done`

TTS completed normally.

Client behavior:

- Mark the response complete.
- Return to idle/ready UI unless another state event says otherwise.

### `client.event`

Generic application JSON relayed between the backend control stream and the RTC
browser data channel.

Payload includes:

- PondSocket control:
  - `event`: string event name
  - `payload`: any valid JSON value
- gRPC control:
  - `RtcClientEvent.event`: string event name
  - `RtcClientEvent.payload_json`: valid JSON document

Client behavior:

- Do not feed this into the conversation state machine.
- Treat it as an application/UI event lane.
- Use it for URLs, images, cards, citations, progress messages, tool results, or
  any other structured app payload.
- Do not use it for assistant audio transport.

### `error`

A command failed or the session hit an error.

Payload includes:

- `message`: human-readable description. Messages are not stable API.
- `code`: stable machine-readable slug. Codes are stable API.
- `recoverable`: whether the session remains usable after this error.
- optional `generation_id`: present when the error pertains to a specific
  caller-supplied response generation (for example a rejected or stale
  `response.start`/`response.delta`/`response.commit`).

Error codes:

| Code | Recoverable | Meaning and client action |
| --- | --- | --- |
| `response_rejected_turn_state` | yes | `response.start` arrived in a turn state that cannot accept it. Retry after the next turn/state event. |
| `response_rejected_user_speech` | yes | `response.start` arrived during active user speech. Retry on `interruption.false_positive` or the next `turn.state_changed`. |
| `response_stale_generation` | yes | `response.delta`/`response.commit` referenced a generation that is no longer active. Stop pumping that generation; the session remains healthy. |
| `response_already_active` | yes | `response.start` while another generation is running. Cancel or finish the active response first. |
| `response_failed` | yes | TTS synthesis failed for the active response. That response is over; the session remains usable. |
| `command_invalid` | yes | One malformed or inapplicable command payload. Fix the payload and continue. |
| `command_failed` | yes | Rust Vox RTC control only: the server could not carry out a valid control command. Retry it or renegotiate; the session remains usable. |
| `session_failed` | no | Unrecoverable session error. Close and recreate the conversation session. |

`response_failed` is a Vox extension beyond the initial stabilization contract
code set: a TTS failure ends one response, not the session, so it must not be
reported as `session_failed`.

Client behavior:

- Only `recoverable: false` (or the transport itself closing) should end the
  call UI. Recoverable errors are per-command failures; handle them and keep
  the session running.
- Old Vox servers omit `code` and `recoverable`. Treat a missing or empty
  `code` as recoverable unless the transport itself closed.
- When `generation_id` is present, scope the failure to that generation: stop
  sending its deltas and wait for the next opportunity to start a response.

## Recommended Client State Machine

Use these client-side states:

- `disconnected`
- `connecting`
- `ready`
- `user_speaking`
- `agent_thinking`
- `agent_speaking`
- `agent_paused_for_possible_barge_in` (legacy Vox servers)
- `interrupted`
- `error`

Recommended transitions:

| Incoming event | Client action |
| --- | --- |
| `session.created` | Move to `ready`; begin sending audio. |
| `input_audio_buffer.speech_started` | Move to `user_speaking` unless assistant is speaking; treat it as a non-destructive candidate signal. |
| `turn.state_changed: listening` | Show user/listening state. |
| `turn.eou.predicted` | Record semantic EOU decision for observability. |
| `turn.state_changed: thinking` | Start LLM generation; send `response.start`, `response.delta`, `response.commit`. |
| `response.created` | Create local response record. |
| `response.audio.delta` | Enqueue assistant audio. |
| `turn.state_changed: speaking` | Move to `agent_speaking`. |
| `turn.state_changed: paused` | Legacy server only: move to `agent_paused_for_possible_barge_in`; keep current audio handling until further instruction. |
| `response.audio.suspend` | Output silence immediately, retain queued audio, and store `candidate_id` as owner. |
| `response.audio.resume` | Resume preserved audio only when `candidate_id` matches the owner. |
| `interruption.detected` | Stop upstream generation for the active response and wait for clear/cancel lifecycle events. |
| `interruption.false_positive` | Resume normal assistant playback state. |
| `response.audio.clear` | Stop playback and drop queued assistant audio immediately. |
| `response.cancelled` | Mark response cancelled; stop sending deltas for it. |
| `response.spoken_text.resolved` | Persist `spoken_text` as the cancelled assistant turn before handling the interrupting user transcript. |
| `turn.state_changed: interrupted` | Move to `interrupted`; wait for the user's transcript or next listening/thinking state. |
| `response.done` | Mark response complete. |
| `error` with `recoverable: false` | Move to `error`; close and reconnect. |
| `error` with `recoverable: true` (or no `code`) | Per-command failure: abort the affected generation if `generation_id` matches, otherwise log and stay in the current state. |

## Important Rules

- Do not treat every `speech_started` during TTS as a confirmed interruption. Vox may reject it as a backchannel and resume TTS.
- `response.audio.suspend` tells the client to become quiet without discarding
  playback; only `response.audio.clear` destroys current and queued audio.
- Run client-side AEC when using loudspeaker playback; Vox should receive the post-AEC mic stream.
- Do stop playback immediately on `response.audio.clear`.
- Do stop sending response text on `response.cancelled`.
- Do not assume `response.done` always arrives after cancellation.
- Do not send a second response while one is still active unless the previous one is done or cancelled.
- Use `turn.state_changed: thinking` as the strongest signal that the user turn is ready for an assistant response.
- Keep audio chunks ordered by `sequence` when present.
- Use `response_id` to ignore stale audio after interruption or cancellation.
- Treat non-default `vad_backend` and `turn_detector` values as experiment flags until you have measured latency and false interruption rate on your own calls.
- Treat `turn.eou.predicted` as a debug/tuning event; the state machine remains authoritative.
