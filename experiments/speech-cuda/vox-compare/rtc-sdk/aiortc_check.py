import asyncio
import json
import logging
import os
import sys
import uuid
from urllib.request import Request, urlopen

from aiortc import AudioStreamTrack, RTCBundlePolicy, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.sdp import candidate_from_sdp
from websockets.asyncio.client import connect


def transport_attributes(sdp):
    return [line for line in sdp.splitlines() if line.startswith(("m=", "a=group:", "a=mid:", "a=setup:", "a=sctp-port:"))]


async def check(base_url, use_key, policy):
    headers = {"Authorization": f"Bearer {use_key}", "Content-Type": "application/json"}
    request = Request(f"{base_url}/v1/rtc/sessions", data=b'{"browser_events":true}', headers=headers)
    with urlopen(request, timeout=5) as response:
        bootstrap = json.load(response)
    topic = f'/rtc/{bootstrap["session_id"]}'
    peer = RTCPeerConnection(RTCConfiguration(iceServers=[], bundlePolicy=policy))
    peer.addTrack(AudioStreamTrack())
    data = peer.createDataChannel("vox-events")
    channel_open = asyncio.Event()
    remote_audio = asyncio.Event()
    answer_seen = asyncio.Event()
    closed = asyncio.Event()
    connected = asyncio.Event()
    signaling_events = []
    negotiated_transport = {}

    @peer.on("connectionstatechange")
    def mark_connected():
        if peer.connectionState == "connected":
            connected.set()

    @data.on("open")
    def mark_data_open():
        channel_open.set()

    @peer.on("track")
    def mark_remote_audio(track):
        if track.kind == "audio":
            remote_audio.set()

    async def exchange(socket):
        async def send(event, payload, action="BROADCAST"):
            await socket.send(json.dumps({
                "action": action, "event": event, "payload": payload,
                "requestId": uuid.uuid4().hex, "channelName": topic,
            }))

        async def finish():
            await channel_open.wait()
            await remote_audio.wait()
            await connected.wait()
            await send("rtc.close", {"reason": "aiortc_check_finished"})

        async def receive():
            joined = False
            async for raw in socket:
                message = json.loads(raw)
                event = message.get("event")
                payload = message.get("payload") or {}
                if len(signaling_events) < 30:
                    signaling_events.append([message.get("action"), event])
                if message.get("action") == "CONNECT" and event == "CONNECTION":
                    await send("join", {}, "JOIN_CHANNEL")
                elif event == "ACKNOWLEDGE" and message.get("channelName") == topic and not joined:
                    joined = True
                    await send("session.update", {"session": {
                        "stt_model": "parakeet-stt:tdt-0.6b-v3", "tts_model": "kokoro-tts:v1.0",
                        "voice": "af_heart", "language": "en", "sample_rate": 48000,
                        "turn_profile": "browser_default", "vad_backend": "silero",
                    }})
                    await peer.setLocalDescription(await peer.createOffer())
                    negotiated_transport["offer"] = transport_attributes(peer.localDescription.sdp)
                    await send("rtc.offer", {"offer": {
                        "type": peer.localDescription.type, "sdp": peer.localDescription.sdp,
                    }, "generation": 1})
                elif event == "rtc.answer":
                    answer = payload["answer"]
                    negotiated_transport["answer"] = transport_attributes(answer["sdp"])
                    await peer.setRemoteDescription(RTCSessionDescription(answer["sdp"], answer["type"]))
                    answer_seen.set()
                elif event == "rtc.ice_candidate" and payload.get("candidate") is not None:
                    remote = payload["candidate"]
                    if not isinstance(remote, dict):
                        raise RuntimeError("Unexpected server candidate envelope")
                    candidate = candidate_from_sdp(remote["candidate"].removeprefix("candidate:"))
                    candidate.sdpMid = remote.get("sdpMid", remote.get("sdp_mid"))
                    candidate.sdpMLineIndex = remote.get("sdpMLineIndex", remote.get("sdp_m_line_index"))
                    if candidate.sdpMid is not None or candidate.sdpMLineIndex is not None:
                        await peer.addIceCandidate(candidate)
                elif event in ("error", "rtc.signaling_error"):
                    raise RuntimeError(f'{event}: {payload.get("message", "no message")}')
                elif event == "rtc.session.closed":
                    closed.set()
                    return

        await asyncio.gather(receive(), finish())

    try:
        endpoint = base_url.replace("http://", "ws://", 1) + "/v1/socket"
        try:
            async with asyncio.timeout(18), connect(endpoint, additional_headers=headers) as socket:
                await exchange(socket)
        except TimeoutError:
            print(json.dumps({"test": "aiortc", "policy": policy.value, "answered": answer_seen.is_set(),
                              "remote_audio": remote_audio.is_set(), "data_channel": data.readyState,
                              "connected": connected.is_set(), "ice": peer.iceConnectionState,
                              "sctp": peer.sctp.state, "transport": negotiated_transport,
                              "closed": closed.is_set(), "signaling_events": signaling_events}), flush=True)
            raise
        if not (answer_seen.is_set() and channel_open.is_set() and remote_audio.is_set() and closed.is_set()):
            raise RuntimeError("Incomplete aiortc negotiation")
        print(json.dumps({"test": "aiortc", "policy": policy.value, "answered": True,
                          "remote_audio": True, "data_channel": "open", "closed": True}), flush=True)
    finally:
        await peer.close()


async def main():
    if os.getenv("VOX_TEST_SCTP_TRACE") == "1":
        logging.basicConfig(level=logging.WARNING)
        logging.getLogger("aiortc.rtcsctptransport").setLevel(logging.DEBUG)
    failed = []
    for policy in (RTCBundlePolicy.BALANCED, RTCBundlePolicy.MAX_BUNDLE):
        try:
            await check(sys.argv[1], os.environ["VOX_API_KEY"], policy)
        except Exception as error:
            failed.append(f"{policy.value}: {type(error).__name__}: {error}")
    if failed:
        raise SystemExit("; ".join(failed))


if __name__ == "__main__":
    asyncio.run(main())
