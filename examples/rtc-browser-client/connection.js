/** WebRTC session negotiation and teardown. */

import { setControlsEnabled } from "./controls.js";
import { bindDataChannel } from "./datachannel.js";
import { refreshDevices } from "./devices.js";
import { aecStateEl, applyAudioBtn, backendPathInput, connectBtn, dataChannelStateEl, httpBaseInput, icePolicyInput, iceStateEl, micStateEl, peerStateEl, playbackStateEl, sendDataEventBtn, turnStateEl } from "./elements.js";
import { log, setStatus, timeline } from "./log.js";
import { openMicStream, startMicMeter, stopMicMeter, updateMicStatus } from "./microphone.js";
import { applyOutputDevice, attachAssistantAudio, restoreAssistantAudio } from "./playout.js";
import { session } from "./session.js";
import { CONTROL_LABEL, deliverHangup, runRescue } from "./rtc-lifecycle.mjs";
import { createBackendSession, createLocalSession, rescueSocketToken } from "./session-auth.mjs";
import { candidateType, closeControlChannel, countSdpCandidates, flushCandidates, openControlChannel, rejectPendingAnswer, sendControlMessage, sendOrQueueCandidate, sendSocketCommand, waitForAnswer, waitForDataControl } from "./signalling.js";
import { stopRtcStats } from "./stats.js";

const SETUP_TIMEOUT_MS = 20_000;

/** Opens a session, negotiates WebRTC, and waits for data-channel control. */
export async function connect() {
  connectBtn.disabled = true;
  const setup = session.lifecycle.enter("setup");
  const mic = await openMicStream();
  if (session.lifecycle.phase !== setup) {
    mic.getTracks().forEach((track) => track.stop());
    return;
  }
  session.micStream = mic;
  const backendPath = backendPathInput.value.trim();
  const { session: created, socketUrl, socketToken } = backendPath
    ? await createBackendSession(backendPath, SETUP_TIMEOUT_MS)
    : await createLocalSession(httpBaseInput.value.trim(), SETUP_TIMEOUT_MS);
  if (session.lifecycle.phase !== setup) return;
  session.sessionId = created.session_id;
  session.backendPath = backendPath;
  session.socketUrl = socketUrl;
  session.iceServers = created.ice_servers;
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
  attachControlChannel(peer);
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
    if (peer.connectionState === "failed") reportPath(peer, "failed");
  };
  peer.oniceconnectionstatechange = () => {
    if (session.pc !== peer) return;
    setStatus(iceStateEl, peer.iceConnectionState);
    reportPath(peer, peer.iceConnectionState);
  };
  peer.onnegotiationneeded = () => {
    if (session.pc === peer && session.lifecycle.phase.kind === "active" && peer.signalingState === "stable") {
      renegotiate(peer).catch((error) => log("rtc.negotiation_error", { message: error.message }));
    }
  };
}

function attachControlChannel(peer) {
  bindDataChannel(peer.createDataChannel(CONTROL_LABEL, { ordered: true }), () => reportPath(peer, "failed"));
}

function iceUsername(sdp) {
  return /^a=ice-ufrag:(.+)$/m.exec(sdp || "")?.[1];
}

async function renegotiate(peer) {
  const phase = session.lifecycle.enter("negotiating");
  try {
    const offer = await peer.createOffer();
    if (session.pc !== peer || session.lifecycle.phase !== phase) return;
    if (iceUsername(offer.sdp) !== iceUsername(peer.currentLocalDescription?.sdp)) {
      await replaceInBand(peer);
    } else {
      await negotiate(false, SETUP_TIMEOUT_MS, offer);
    }
  } finally {
    if (session.lifecycle.phase === phase) session.lifecycle.enter("active");
  }
}

async function replaceInBand(peer) {
  const phase = session.lifecycle.enter("restarting");
  phase.prior = { peer, channel: session.dataChannel };
  createPeer();
  try {
    await negotiate(true, SETUP_TIMEOUT_MS);
    await waitForDataControl(SETUP_TIMEOUT_MS);
    peer.close();
  } catch (error) {
    if (session.lifecycle.phase === phase) {
      session.pc.close();
      session.pc = peer;
      session.dataChannel = phase.prior.channel;
      session.lifecycle.enter("active");
      reportPath(peer, peer.iceConnectionState);
    }
    throw error;
  }
}

async function negotiate(restart, timeoutMs, proposedOffer) {
  const peer = session.pc;
  session.pendingCandidates = [];
  session.negotiationGeneration += 1;
  const offer = proposedOffer || await peer.createOffer({ iceRestart: restart });
  if (session.pc !== peer || session.lifecycle.phase.kind === "closing") return;
  await peer.setLocalDescription(offer);
  if (session.pc !== peer || session.lifecycle.phase.kind === "closing") return;
  const localDescription = peer.localDescription;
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

function reportPath(peer, state) {
  if (session.pc !== peer) return;
  if (session.lifecycle.phase.kind === "restarting") return;
  const id = session.sessionId;
  session.lifecycle.pathChanged(state, (current) => reconnect(peer, id, current), (error) => {
    log("rtc.rescue_failed", { message: error.message, cause: error.cause?.message });
    if (session.sessionId === id) {
      disconnect().catch((cleanupError) => log("rtc.cleanup_error", { message: cleanupError.message }));
    }
  });
}

async function reconnect(peer, id, current) {
  const sameCall = () => current() && session.sessionId === id && session.pc === peer;
  await runRescue({
    current: sameCall,
    cleanup: closeControlChannel,
    join: async (remaining, socketTimeout) => {
      const token = await rescueSocketToken(session.backendPath, id, remaining());
      if (!sameCall()) return;
      await openControlChannel(session.socketUrl, token, { configure: false, timeoutMs: Math.min(socketTimeout, remaining()) });
    },
    restart: async (remaining) => {
      if (peer.signalingState === "have-local-offer") await peer.setLocalDescription({ type: "rollback" });
      if (!sameCall()) return;
      if (!["open", "connecting"].includes(session.dataChannel?.readyState)) attachControlChannel(peer);
      await negotiate(true, remaining());
      if (sameCall()) await waitForDataControl(remaining());
    }
  });
}

/** Delivers hang-up before disposing of local media and control resources. */
export async function disconnect() {
  if (session.lifecycle.phase.kind === "closing") return;
  const prior = session.lifecycle.phase.prior;
  session.lifecycle.enter("closing");
  setControlsEnabled(false);
  sendDataEventBtn.disabled = true;
  applyAudioBtn.disabled = true;
  await deliverHangup(prior?.channel || session.dataChannel, sendSocketCommand)
    .catch((error) => log("rtc.hangup_error", { message: error.message }));
  session.dataChannel?.close();
  closeControlChannel();
  session.pc?.close();
  prior?.peer.close();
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
  session.backendPath = null;
  session.socketUrl = null;
  session.lifecycle.enter("idle");
  setStatus(peerStateEl, "idle");
  setStatus(iceStateEl, "idle");
  setStatus(dataChannelStateEl, "idle");
  setStatus(playbackStateEl, "idle");
  setStatus(turnStateEl, "idle");
  setStatus(aecStateEl, "unknown");
  setStatus(micStateEl, "idle");
  connectBtn.disabled = false;
}
