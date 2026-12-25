/** WebRTC session negotiation and teardown. */

import { setControlsEnabled } from "./controls.js";
import { bindDataChannel } from "./datachannel.js";
import { refreshDevices } from "./devices.js";
import { aecStateEl, apiKeyInput, applyAudioBtn, connectBtn, dataChannelStateEl, httpBaseInput, icePolicyInput, iceStateEl, micStateEl, peerStateEl, playbackStateEl, sendDataEventBtn, turnStateEl } from "./elements.js";
import { log, setStatus, timeline } from "./log.js";
import { openMicStream, startMicMeter, stopMicMeter, updateMicStatus } from "./microphone.js";
import { applyOutputDevice, attachAssistantAudio, restoreAssistantAudio } from "./playout.js";
import { session } from "./session.js";
import { candidateType, closeControlChannel, countSdpCandidates, flushCandidates, openControlChannel, rejectPendingAnswer, sendControlMessage, sendOrQueueCandidate, waitForAnswer } from "./signalling.js";
import { stopRtcStats } from "./stats.js";

async function postJson(path, body, token = null) {
  const headers = { "content-type": "application/json" };
  const authToken = token || apiKeyInput.value.trim();
  if (authToken) headers.authorization = `Bearer ${authToken}`;
  const response = await fetch(`${httpBaseInput.value.replace(/\/$/, "")}${path}`, {
    method: "POST",
    headers,
    body: JSON.stringify(body)
  });
  if (!response.ok) {
    throw new Error(`${response.status} ${await response.text()}`);
  }
  return response.json();
}

export async function connect() {
  connectBtn.disabled = true;
  const created = await postJson("/v1/rtc/sessions", {});
  session.sessionId = created.session_id;
  session.socketTicket = created.socket_ticket;
  log("session", created);
  timeline("session", { session_id: session.sessionId });

  session.pc = new RTCPeerConnection({
    iceServers: created.ice_servers,
    iceTransportPolicy: icePolicyInput.value
  });
  bindDataChannel(session.pc.createDataChannel("vox-events", { ordered: true }));
  session.pc.ontrack = (event) => {
    session.remoteStream = event.streams[0];
    attachAssistantAudio();
    log("track", { kind: event.track.kind });
    timeline("track", { kind: event.track.kind });
  };
  session.pc.ondatachannel = (event) => {
    bindDataChannel(event.channel);
  };
  session.pc.onicecandidate = async (event) => {
    const candidate = event.candidate ? event.candidate.toJSON() : null;
    const type = candidateType(candidate);
    log("local.ice_candidate", { type, candidate });
    timeline("local.ice_candidate", { candidateType: type });
    if (!session.controlJoined) {
      session.pendingCandidates.push(candidate);
      return;
    }
    sendOrQueueCandidate(candidate);
  };
  session.pc.onconnectionstatechange = () => {
    setStatus(peerStateEl, session.pc.connectionState);
    log("pc.connectionState", { state: session.pc.connectionState });
  };
  session.pc.oniceconnectionstatechange = () => {
    setStatus(iceStateEl, session.pc.iceConnectionState);
    log("pc.iceConnectionState", { state: session.pc.iceConnectionState });
  };
  session.pc.onicegatheringstatechange = () => {
    log("pc.iceGatheringState", {
      state: session.pc.iceGatheringState,
      localCandidateCount: countSdpCandidates(session.pc.localDescription && session.pc.localDescription.sdp)
    });
  };
  session.pc.onicecandidateerror = (event) => {
    log("local.ice_candidate_error", {
      url: event.url,
      address: event.address,
      port: event.port,
      errorCode: event.errorCode,
      errorText: event.errorText
    });
    timeline("local.ice_candidate_error", { candidateType: event.errorCode || "error" });
  };

  await openControlChannel();

  session.micStream = await openMicStream();
  for (const track of session.micStream.getAudioTracks()) {
    updateMicStatus(track);
    session.pc.addTrack(track, session.micStream);
  }
  startMicMeter(session.micStream);
  await refreshDevices();
  await applyOutputDevice().catch((error) => log("speaker.output_error", { message: error.message }));

  session.negotiationGeneration += 1;
  const offer = await session.pc.createOffer();
  await session.pc.setLocalDescription(offer);
  const localDescription = session.pc.localDescription;
  if (!localDescription || !localDescription.sdp) {
    throw new Error("Local SDP offer is missing after setLocalDescription");
  }
  log("offer.ready", {
    iceGatheringState: session.pc.iceGatheringState,
    localCandidateCount: countSdpCandidates(localDescription.sdp),
    trickle: true
  });
  timeline("offer.ready", { candidateType: String(countSdpCandidates(localDescription.sdp)) });
  const answer = waitForAnswer(session.negotiationGeneration);
  const sent = sendControlMessage("rtc.offer", {
    offer: {
      type: localDescription.type,
      sdp: localDescription.sdp
    },
    generation: session.negotiationGeneration
  });
  if (!sent) {
    rejectPendingAnswer(new Error("PondSocket RTC channel is not joined"));
    throw new Error("PondSocket RTC channel is not joined");
  }
  flushCandidates();
  await answer;

  applyAudioBtn.disabled = false;
}

export async function disconnect() {
  setControlsEnabled(false);
  sendDataEventBtn.disabled = true;
  applyAudioBtn.disabled = true;
  closeControlChannel();
  if (session.pc) await session.pc.close();
  if (session.micStream) session.micStream.getTracks().forEach((track) => track.stop());
  stopMicMeter();
  stopRtcStats();
  session.assistantSpeaking = false;
  restoreAssistantAudio();
  session.dataChannel = null;
  session.pc = null;
  session.micStream = null;
  session.remoteStream = null;
  session.sessionId = null;
  setStatus(peerStateEl, "idle");
  setStatus(iceStateEl, "idle");
  setStatus(dataChannelStateEl, "idle");
  setStatus(playbackStateEl, "idle");
  setStatus(turnStateEl, "idle");
  setStatus(aecStateEl, "unknown");
  setStatus(micStateEl, "idle");
  connectBtn.disabled = false;
}
