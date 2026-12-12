import asyncio
import json
import os
import sys
import uuid
from urllib.request import Request, urlopen

from aiortc import AudioStreamTrack, RTCBundlePolicy, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.sdp import candidate_from_sdp
from websockets.asyncio.client import connect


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
            if peer.connectionState != "connected":
                raise RuntimeError("Data channel opened before WebRTC connected")
            await send("rtc.close", {"reason": "aiortc_check_finished"})

        async def receive():
            joined = False
            async for raw in socket:
                message = json.loads(raw)
                event = message.get("event")
                payload = message.get("payload") or {}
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
                    await send("rtc.offer", {"offer": {
                        "type": peer.localDescription.type, "sdp": peer.localDescription.sdp,
                    }, "generation": 1})
                elif event == "rtc.answer":
                    answer = payload["answer"]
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
        async with asyncio.timeout(18), connect(endpoint, additional_headers=headers) as socket:
            await exchange(socket)
        if not (answer_seen.is_set() and channel_open.is_set() and remote_audio.is_set() and closed.is_set()):
            raise RuntimeError("Incomplete aiortc negotiation")
        print(json.dumps({"test": "aiortc", "policy": policy.value, "answered": True,
                          "remote_audio": True, "data_channel": "open", "closed": True}), flush=True)
    finally:
        await peer.close()


async def main():
    for policy in (RTCBundlePolicy.BALANCED, RTCBundlePolicy.MAX_BUNDLE):
        await check(sys.argv[1], os.environ["VOX_API_KEY"], policy)


if __name__ == "__main__":
    asyncio.run(main())
