/** WebRTC session negotiation and teardown. */

import { setControlsEnabled } from "./controls.js";
import { bindDataChannel } from "./datachannel.js";
import { refreshDevices } from "./devices.js";
import { aecStateEl, applyAudioBtn, backendPathInput, connectBtn, dataChannelStateEl, httpBaseInput, icePolicyInput, iceStateEl, micStateEl, peerStateEl, playbackStateEl, sendDataEventBtn, turnStateEl } from "./elements.js";
import { log, setStatus, timeline } from "./log.js";
import { openMicStream, startMicMeter, stopMicMeter, updateMicStatus } from "./microphone.js";
import { applyOutputDevice, attachAssistantAudio, restoreAssistantAudio, setAssistantSpeaking } from "./playout.js";
import { controlChannel, session } from "./session.js";
import { budget, ControlSocketLost, withinBudget, CONTROL_LABEL, deliverHangup, Phase, RESCUE_RESTART_TIMEOUT_MS, runRescue } from "./rtc-lifecycle.mjs";
import { createBackendSession, createLocalSession, rescueSocketToken } from "./session-auth.mjs";
import { candidateType, closeControlChannel, countSdpCandidates, flushCandidates, openControlChannel, rejectNegotiation, rejectPendingAnswer, sendControlMessage, sendOrQueueCandidate, sendSocketCommand, sessionSettings, waitForAnswer, waitForDataControl, waitWhileJoined } from "./signalling.js";
import { stopRtcStats } from "./stats.js";

const SETUP_TIMEOUT_MS = 20_000;

class PriorPathLost extends Error {}

/** Opens a session, negotiates WebRTC, and waits for data-channel control. */
export async function connect() {
  connectBtn.disabled = true;
  const setup = session.lifecycle.enter(Phase.setup());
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
  await openControlChannel(socketUrl, socketToken, SETUP_TIMEOUT_MS);
  sendSocketCommand("session.update", { session: sessionSettings() });
  await refreshDevices();
  await applyOutputDevice().catch((error) => log("speaker.output_error", { message: error.message }));
  const remaining = budget(SETUP_TIMEOUT_MS);
  const peer = session.pc;
  const offer = await withinBudget(() => peer.createOffer(), remaining);
  try {
    await sendOffer(peer, offer, remaining);
    await waitForDataControl(remaining());
  } catch (error) {
    if (!(error instanceof ControlSocketLost) || !session.lifecycle.isCurrent(setup)) throw error;
    const rescue = session.lifecycle.enter(Phase.rescuing());
    await reconnect(session.pc, session.sessionId, () => session.lifecycle.isCurrent(rescue));
  }
  if (!session.lifecycle.ready) return;
  applyAudioBtn.disabled = false;
}

function createPeer() {
  const peer = new RTCPeerConnection({ iceServers: session.iceServers, iceTransportPolicy: icePolicyInput.value });
  session.pc = peer;
  session.pendingCandidates = [];
  let remoteStream;
  const playPeerAudio = () => {
    if (session.pc !== peer || !remoteStream) return;
    session.remoteStream = remoteStream;
    attachAssistantAudio();
  };
  attachControlChannel(peer);
  for (const track of session.micStream.getAudioTracks()) {
    updateMicStatus(track);
    peer.addTrack(track, session.micStream);
  }
  peer.ontrack = (event) => {
    if (session.pc !== peer) return;
    remoteStream = event.streams[0];
    if (!session.lifecycle.prior) playPeerAudio();
    timeline("track", { kind: event.track.kind });
  };
  peer.onicecandidate = (event) => {
    if (session.pc !== peer) return;
    const candidate = event.candidate ? event.candidate.toJSON() : null;
    timeline("local.ice_candidate", { candidateType: candidateType(candidate) });
    sendOrQueueCandidate(candidate);
  };
  peer.onconnectionstatechange = () => {
    if (session.pc === peer) setStatus(peerStateEl, peer.connectionState);
    if (peer.connectionState === "failed") reportPath(peer, "failed");
  };
  peer.oniceconnectionstatechange = () => {
    if (session.pc === peer) setStatus(iceStateEl, peer.iceConnectionState);
    reportPath(peer, peer.iceConnectionState);
  };
  peer.onnegotiationneeded = () => {
    if (session.pc === peer && session.lifecycle.phase.kind === "active" && peer.signalingState === "stable") {
      return renegotiate(peer).catch((error) => log("rtc.negotiation_error", { message: error.message }));
    }
  };
  return playPeerAudio;
}

function attachControlChannel(peer) {
  bindDataChannel(peer.createDataChannel(CONTROL_LABEL, { ordered: true }), () => reportPath(peer, "failed"));
}

function iceUsername(sdp) {
  return /^a=ice-ufrag:(.+)$/m.exec(sdp || "")?.[1];
}

async function renegotiate(peer) {
  const phase = session.lifecycle.enter(Phase.negotiating());
  try {
    const remaining = budget(SETUP_TIMEOUT_MS);
    const offer = await withinBudget(() => peer.createOffer(), remaining);
    if (session.pc !== peer || !session.lifecycle.isCurrent(phase)) return;
    if (iceUsername(offer.sdp) !== iceUsername(peer.currentLocalDescription?.sdp)) {
      await replaceInBand(peer);
    } else {
      await sendOffer(peer, offer, remaining);
    }
  } finally {
    session.lifecycle.finishNegotiation(phase);
  }
}

async function replaceInBand(peer) {
  const prior = { peer, channel: session.dataChannel };
  const abort = new AbortController();
  const phase = session.lifecycle.continueOnPath(Phase.restarting(prior, abort));
  const remaining = budget(RESCUE_RESTART_TIMEOUT_MS);
  const playReplacement = createPeer();
  const interruption = new Promise((_, reject) => {
    abort.signal.addEventListener("abort", () => reject(abort.signal.reason), { once: true });
  });
  reportPath(peer, peer.iceConnectionState);
  const negotiation = async () => {
    await restartIce(session.pc, remaining);
    if (session.lifecycle.isCurrent(phase)) await waitForDataControl(remaining());
  };
  try {
    await Promise.race([negotiation(), interruption]);
    playReplacement();
    peer.close();
  } catch (error) {
    if (session.lifecycle.isCurrent(phase)) {
      rejectNegotiation(error);
      session.pc.close();
      session.pc = peer;
      session.dataChannel = prior.channel;
      session.lifecycle.continueOnPath(Phase.active());
      const priorLost = error instanceof PriorPathLost || prior.channel?.readyState !== "open";
      reportPath(peer, priorLost ? "failed" : peer.iceConnectionState);
    }
    throw error;
  }
}

async function restartIce(peer, remaining) {
  const options = { iceRestart: true };
  const offer = await withinBudget(() => peer.createOffer(options), remaining);
  await sendOffer(peer, offer, remaining, options);
}

async function sendOffer(peer, offer, remaining, { iceRestart = false } = {}) {
  if (session.pc !== peer || session.lifecycle.phase.kind === "closing") return;
  session.pendingCandidates = [];
  session.negotiationGeneration += 1;
  await withinBudget(() => peer.setLocalDescription(offer), remaining);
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
  session.handoffGeneration = session.lifecycle.ready ? null : session.negotiationGeneration;
  const answer = waitForAnswer(session.negotiationGeneration, remaining());
  const sent = sendControlMessage("rtc.offer", {
    offer: {
      type: localDescription.type,
      sdp: localDescription.sdp
    },
    generation: session.negotiationGeneration,
    restart: iceRestart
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
  const prior = session.lifecycle.prior;
  if (prior) {
    if (prior.peer === peer) {
      return session.lifecycle.observePath(state, () => {
        session.lifecycle.interruptReplacement(new PriorPathLost("Old RTC path lost during replacement"));
      });
    }
    if (session.pc === peer && (state === "failed" || state === "closed")) {
      session.lifecycle.interruptReplacement(new Error("Replacement RTC path failed"));
    }
    return;
  }
  if (session.pc !== peer) return;
  const id = session.sessionId;
  return session.lifecycle.pathChanged(state, (current) => reconnect(peer, id, current), (error) => {
    log("rtc.rescue_failed", { message: error.message, cause: error.cause?.message });
    if (session.sessionId === id) {
      disconnect().catch((cleanupError) => log("rtc.cleanup_error", { message: cleanupError.message }));
    }
  });
}

async function reconnect(peer, id, current) {
  let previousSignaling = Promise.resolve();
  const sameCall = () => current() && session.sessionId === id && session.pc === peer;
  await runRescue({
    current: sameCall,
    cleanup: () => {
      previousSignaling = Promise.all([previousSignaling, session.controlMessageChain]);
      closeControlChannel();
    },
    join: async (remaining, socketTimeout) => {
      const token = await rescueSocketToken(session.backendPath, id, remaining());
      if (!sameCall()) return;
      await openControlChannel(session.socketUrl, token, Math.min(socketTimeout, remaining()));
    },
    restart: async (remaining) => {
      await withinBudget(() => waitWhileJoined(previousSignaling), remaining);
      if (!sameCall()) return;
      if (peer.signalingState === "have-local-offer") await withinBudget(() => peer.setLocalDescription({ type: "rollback" }), remaining);
      if (!sameCall()) return;
      if (!["open", "connecting"].includes(session.dataChannel?.readyState)) attachControlChannel(peer);
      await restartIce(peer, remaining);
      if (sameCall()) await waitForDataControl(remaining());
    }
  });
}

/** Delivers hang-up before disposing of local media and control resources. */
export async function disconnect() {
  if (session.lifecycle.phase.kind === "closing") return;
  const prior = session.lifecycle.prior;
  const channel = controlChannel();
  session.lifecycle.enter(Phase.closing());
  setControlsEnabled(false);
  sendDataEventBtn.disabled = true;
  applyAudioBtn.disabled = true;
  if (session.sessionId) {
    try {
      if (!await deliverHangup(channel, sendSocketCommand)) {
        log("rtc.hangup_error", { message: "RTC control is unavailable; hang-up could not be sent" });
      }
    } catch (error) {
      log("rtc.hangup_error", { message: error.message });
    }
  }
  session.dataChannel?.close();
  closeControlChannel();
  session.pc?.close();
  prior?.peer.close();
  if (session.micStream) session.micStream.getTracks().forEach((track) => track.stop());
  stopMicMeter();
  stopRtcStats();
  setAssistantSpeaking(false);
  restoreAssistantAudio();
  session.dataChannel = null;
  session.pc = null;
  session.micStream = null;
  session.remoteStream = null;
  session.sessionId = null;
  session.backendPath = null;
  session.socketUrl = null;
  session.lifecycle.enter(Phase.idle());
  setStatus(peerStateEl, "idle");
  setStatus(iceStateEl, "idle");
  setStatus(dataChannelStateEl, "idle");
  setStatus(playbackStateEl, "idle");
  setStatus(turnStateEl, "idle");
  setStatus(aecStateEl, "unknown");
  setStatus(micStateEl, "idle");
  connectBtn.disabled = false;
}
