/** WebRTC session negotiation and teardown. */

import { setControlsEnabled } from "./controls.js";
import { bindDataChannel } from "./datachannel.js";
import { refreshDevices } from "./devices.js";
import { aecStateEl, applyAudioBtn, backendPathInput, connectBtn, dataChannelStateEl, httpBaseInput, icePolicyInput, iceStateEl, micStateEl, peerStateEl, playbackStateEl, sendDataEventBtn, turnStateEl } from "./elements.js";
import { log, setStatus, timeline } from "./log.js";
import { openMicStream, startMicMeter, stopMicMeter, updateMicStatus } from "./microphone.js";
import { applyOutputDevice, attachAssistantAudio, restoreAssistantAudio } from "./playout.js";
import { session } from "./session.js";
import { createBackendSession, createLocalSession, rescueSocketToken } from "./session-auth.mjs";
import { candidateType, closeControlChannel, countSdpCandidates, flushCandidates, openControlChannel, rejectPendingAnswer, sendControlMessage, sendOrQueueCandidate, waitForAnswer, waitForDataControl } from "./signalling.js";
import { stopRtcStats } from "./stats.js";

const RESCUE_GRACE_MS = 15_000;
const SETUP_TIMEOUT_MS = 20_000;

export async function connect() {
  connectBtn.disabled = true;
  session.micStream = await openMicStream();
  const backendPath = backendPathInput.value.trim();
  const { session: created, socketUrl, socketToken } = backendPath
    ? await createBackendSession(backendPath, SETUP_TIMEOUT_MS)
    : await createLocalSession(httpBaseInput.value.trim(), SETUP_TIMEOUT_MS);
  session.sessionId = created.session_id;
  session.backendPath = backendPath;
  session.socketUrl = socketUrl;
  session.iceServers = created.ice_servers;
  session.hasConnected = false;
  session.inBandReady = false;
  log("session", { session_id: session.sessionId });
  timeline("session", { session_id: session.sessionId });
  startMicMeter(session.micStream);
  createPeer();
  await openControlChannel(socketUrl, socketToken, { configure: true, timeoutMs: SETUP_TIMEOUT_MS });
  await refreshDevices();
  await applyOutputDevice().catch((error) => log("speaker.output_error", { message: error.message }));
  await negotiate(false, SETUP_TIMEOUT_MS);
  await waitForDataControl(SETUP_TIMEOUT_MS);
  applyAudioBtn.disabled = false;
}

function createPeer() {
  const peer = new RTCPeerConnection({ iceServers: session.iceServers, iceTransportPolicy: icePolicyInput.value });
  session.pc = peer;
  session.pendingCandidates = [];
  bindDataChannel(peer.createDataChannel("vox-control", { ordered: true }), () => rescuePeer(peer));
  for (const track of session.micStream.getAudioTracks()) {
    updateMicStatus(track);
    peer.addTrack(track, session.micStream);
  }
  peer.ontrack = (event) => {
    if (session.pc !== peer) return;
    session.remoteStream = event.streams[0];
    attachAssistantAudio();
    timeline("track", { kind: event.track.kind });
  };
  peer.onicecandidate = (event) => {
    if (session.pc !== peer) return;
    const candidate = event.candidate ? event.candidate.toJSON() : null;
    timeline("local.ice_candidate", { candidateType: candidateType(candidate) });
    sendOrQueueCandidate(candidate);
  };
  peer.onconnectionstatechange = () => {
    if (session.pc !== peer) return;
    setStatus(peerStateEl, peer.connectionState);
    if (peer.connectionState === "failed") rescuePeer(peer);
  };
  peer.oniceconnectionstatechange = () => {
    if (session.pc !== peer) return;
    setStatus(iceStateEl, peer.iceConnectionState);
    if (["disconnected", "failed"].includes(peer.iceConnectionState)) rescuePeer(peer);
  };
  peer.onnegotiationneeded = () => {
    if (session.pc === peer && session.inBandReady && peer.signalingState === "stable" && !session.renegotiating) {
      renegotiate(peer).catch((error) => log("rtc.negotiation_error", { message: error.message }));
    }
  };
}

function iceUsername(sdp) {
  return /^a=ice-ufrag:(.+)$/m.exec(sdp || "")?.[1];
}

async function renegotiate(peer) {
  session.renegotiating = true;
  try {
    const offer = await peer.createOffer();
    if (session.pc !== peer || !session.inBandReady) return;
    if (iceUsername(offer.sdp) === iceUsername(peer.currentLocalDescription?.sdp)) {
      await negotiate(false, SETUP_TIMEOUT_MS, offer);
      return;
    }
    session.previousControl = session.dataChannel;
    session.inBandReady = false;
    createPeer();
    try {
      await negotiate(true, SETUP_TIMEOUT_MS);
      await waitForDataControl(SETUP_TIMEOUT_MS);
    } finally {
      session.previousControl = null;
      peer.close();
    }
  } catch (error) {
    if (!session.inBandReady && session.pc) rescuePeer(session.pc);
    throw error;
  } finally {
    session.renegotiating = false;
  }
}

async function negotiate(restart, timeoutMs, proposedOffer) {
  session.negotiationGeneration += 1;
  const offer = proposedOffer || await session.pc.createOffer({ iceRestart: restart });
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
  const answer = waitForAnswer(session.negotiationGeneration, timeoutMs);
  const sent = sendControlMessage("rtc.offer", {
    offer: {
      type: localDescription.type,
      sdp: localDescription.sdp
    },
    generation: session.negotiationGeneration,
    restart
  });
  if (!sent) {
    rejectPendingAnswer(new Error("RTC control transport is unavailable"));
    await answer;
    return;
  }
  flushCandidates();
  await answer;
}

function rescuePeer(peer) {
  if (session.pc !== peer || !session.hasConnected || session.disconnecting || session.rescue) return;
  const id = session.sessionId;
  session.inBandReady = false;
  session.rescue = reconnect(id)
    .catch(async (error) => {
      log("rtc.rescue_failed", { message: error.message });
      if (session.sessionId === id) await disconnect();
    })
    .finally(() => { session.rescue = null; });
}

async function reconnect(id) {
  const expires = performance.now() + RESCUE_GRACE_MS;
  const remaining = () => Math.max(1, Math.ceil(expires - performance.now()));
  while (session.sessionId === id && !session.disconnecting && performance.now() < expires) {
    closeControlChannel();
    try {
      const socketToken = await rescueSocketToken(session.backendPath, id, remaining());
      if (session.sessionId !== id || session.disconnecting) return;
      await openControlChannel(session.socketUrl, socketToken, { configure: false, timeoutMs: Math.min(1500, remaining()) });
      if (session.sessionId !== id || session.disconnecting) return;
      const previous = session.pc;
      createPeer();
      previous?.close();
      await negotiate(true, remaining());
      await waitForDataControl(remaining());
      return;
    } catch (error) {
      if (performance.now() >= expires) throw error;
      await new Promise((resolve) => setTimeout(resolve, Math.min(250, remaining())));
    }
  }
  if (session.sessionId === id && !session.disconnecting) throw new Error("RTC rescue window elapsed");
}

export async function disconnect() {
  session.disconnecting = true;
  setControlsEnabled(false);
  sendDataEventBtn.disabled = true;
  applyAudioBtn.disabled = true;
  sendControlMessage("rtc.close", { reason: "browser_disconnected" });
  closeControlChannel();
  if (session.pc) await session.pc.close();
  if (session.micStream) session.micStream.getTracks().forEach((track) => track.stop());
  stopMicMeter();
  stopRtcStats();
  session.assistantSpeaking = false;
  restoreAssistantAudio();
  session.dataChannel = null;
  session.previousControl = null;
  session.pc = null;
  session.micStream = null;
  session.remoteStream = null;
  session.sessionId = null;
  session.backendPath = null;
  session.socketUrl = null;
  session.inBandReady = false;
  session.hasConnected = false;
  session.disconnecting = false;
  setStatus(peerStateEl, "idle");
  setStatus(iceStateEl, "idle");
  setStatus(dataChannelStateEl, "idle");
  setStatus(playbackStateEl, "idle");
  setStatus(turnStateEl, "idle");
  setStatus(aecStateEl, "unknown");
  setStatus(micStateEl, "idle");
  connectBtn.disabled = false;
}
