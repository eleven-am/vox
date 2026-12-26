/** PondSocket control channel signalling and ICE candidate delivery. */

import { setControlsEnabled } from "./controls.js";
import { sttModelInput, ttsModelInput, turnDetectorInput, turnPreviewsInput, turnProfileInput, voiceInput } from "./elements.js";
import { handleWireEvent } from "./events.js";
import { log, timeline } from "./log.js";
import { session } from "./session.js";
import { openRtcSocket } from "./session-auth.mjs";

function nextRequestId() {
  if (window.crypto && typeof window.crypto.randomUUID === "function") {
    return window.crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export function candidateType(candidate) {
  if (!candidate) return "end";
  const text = typeof candidate === "string" ? candidate : candidate.candidate || "";
  const match = text.match(/\styp\s([a-z0-9]+)/i);
  return match ? match[1] : "unknown";
}

export function countSdpCandidates(sdp) {
  if (!sdp) return 0;
  return sdp.split(/\r?\n/).filter((line) => line.startsWith("a=candidate:")).length;
}

function controlMessageToWire(message) {
  const payload = message && typeof message.payload === "object" && message.payload !== null && !Array.isArray(message.payload)
    ? message.payload
    : { payload: message.payload ?? null };
  return { type: message.event, ...payload };
}

function sendControlSocketEnvelope(action, event, payload = {}) {
  if (!session.controlSocket || session.controlSocket.readyState !== WebSocket.OPEN || !session.controlJoined || !session.controlChannelName) {
    return false;
  }
  session.controlSocket.send(JSON.stringify({
    action,
    channelName: session.controlChannelName,
    requestId: nextRequestId(),
    event,
    payload
  }));
  return true;
}

export function sendControlMessage(event, payload = {}) {
  const channel = session.previousControl || (session.inBandReady && session.dataChannel);
  if (channel?.readyState === "open") {
    channel.send(JSON.stringify({ control: true, event, payload }));
    return true;
  }
  return sendControlSocketEnvelope("BROADCAST", event, payload);
}

export function hasControl() {
  return session.previousControl?.readyState === "open"
    || (session.inBandReady && session.dataChannel?.readyState === "open")
    || session.controlJoined;
}

function sendControlJoin() {
  if (
    !session.controlSocket
    || session.controlSocket.readyState !== WebSocket.OPEN
    || !session.controlChannelName
    || session.controlJoinRequested
  ) {
    return;
  }
  session.controlJoinRequested = true;
  session.controlSocket.send(JSON.stringify({
    action: "JOIN_CHANNEL",
    channelName: session.controlChannelName,
    requestId: nextRequestId(),
    event: "join",
    payload: {}
  }));
}

function sendRtcCandidate(candidate) {
  return sendControlMessage("rtc.ice_candidate", {
    candidate,
    generation: session.negotiationGeneration
  });
}

/**
 * Sends a local ICE candidate over the control channel, or queues it and
 * records `candidate.error` when the channel cannot take it.
 */
export function sendOrQueueCandidate(candidate) {
  if (!sendRtcCandidate(candidate)) {
    session.pendingCandidates.push(candidate);
    timeline("candidate.error", { candidateType: candidateType(candidate) });
  }
}

export function flushCandidates() {
  if (!hasControl()) return;
  const candidates = session.pendingCandidates;
  session.pendingCandidates = [];
  for (const candidate of candidates) {
    sendOrQueueCandidate(candidate);
  }
}

export function waitForAnswer(generation, timeoutMs) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => rejectPendingAnswer(new Error("RTC answer timed out")), timeoutMs);
    session.answerWaiter = {
      generation,
      resolve: (event) => { clearTimeout(timer); resolve(event); },
      reject: (error) => { clearTimeout(timer); reject(error); }
    };
  });
}

export function rejectPendingAnswer(error) {
  if (!session.answerWaiter) return;
  session.answerWaiter.reject(error);
  session.answerWaiter = null;
}

export function waitForDataControl(timeoutMs) {
  if (session.inBandReady) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => finishDataControl(new Error("RTC data channel timed out")), timeoutMs);
    session.dataControlWaiter = {
      finish: (error) => {
        clearTimeout(timer);
        if (error) reject(error);
        else resolve();
      }
    };
  });
}

function finishDataControl(error) {
  const waiter = session.dataControlWaiter;
  session.dataControlWaiter = null;
  waiter?.finish(error);
}

function sessionSettings() {
  return {
    stt_model: sttModelInput.value,
    tts_model: ttsModelInput.value,
    voice: voiceInput.value,
    turn_profile: turnProfileInput.value,
    vad_backend: "silero",
    turn_detector: turnDetectorInput.value,
    ...(turnPreviewsInput.checked ? { turn_previews: true } : {})
  };
}

export function receiveDataControl(message) {
  session.controlMessageChain = session.controlMessageChain
    .then(() => handleWireControl(controlMessageToWire(message)))
    .catch((error) => {
      log("datachannel.message_error", { message: error.message });
      rejectPendingAnswer(error);
    });
}

async function handleWireControl(event) {
  if (event.type === "rtc.control.ready") {
    session.inBandReady = true;
    session.previousControl = null;
    session.hasConnected = true;
    finishDataControl();
    flushCandidates();
    setControlsEnabled(true);
    return;
  }
  const eventGeneration = Number.isInteger(event.generation) ? event.generation : null;
  if (eventGeneration !== null && eventGeneration !== session.negotiationGeneration) {
    log("socket.stale_generation", {
      type: event.type,
      generation: eventGeneration,
      current: session.negotiationGeneration
    });
    return;
  }
  if (event.type === "rtc.answer") {
    await session.pc.setRemoteDescription(event.answer);
    log("answer", {
      session_id: event.session_id,
      type: event.answer && event.answer.type,
      generation: eventGeneration
    });
    timeline("answer", { session_id: event.session_id });
    if (session.answerWaiter && session.answerWaiter.generation === session.negotiationGeneration) {
      session.answerWaiter.resolve(event);
      session.answerWaiter = null;
    }
    return;
  }
  if (event.type === "rtc.ice_candidate") {
    if (event.candidate !== null) {
      await session.pc.addIceCandidate(event.candidate);
    }
    log("remote.ice_candidate", {
      type: candidateType(event.candidate),
      generation: eventGeneration
    });
    return;
  }
  if (event.type === "rtc.signaling_error") {
    rejectPendingAnswer(new Error(event.message || "RTC signaling failed"));
  }
  handleWireEvent(event);
}

export function openControlChannel(socketUrl, socketToken, { configure, timeoutMs }) {
  return new Promise((resolve, reject) => {
    session.controlChannelName = `/rtc/${session.sessionId}`;
    session.controlJoined = false;
    session.controlJoinRequested = false;
    const socket = openRtcSocket(socketUrl, socketToken);
    session.controlSocket = socket;
    const finish = (error) => {
      clearTimeout(timer);
      if (error) reject(error);
      else resolve();
    };
    const timer = setTimeout(() => {
      finish(new Error("RTC setup or rescue timed out"));
      socket.close();
    }, timeoutMs);
    socket.onmessage = (event) => {
      if (session.controlSocket !== socket) return;
      session.controlMessageChain = session.controlMessageChain.then(async () => {
        const payload = JSON.parse(event.data);
        if (payload.action === "CONNECT" && payload.event === "CONNECTION") {
          sendControlJoin();
          return;
        }
        if (payload.event === "ACKNOWLEDGE" && payload.channelName === session.controlChannelName && !session.controlJoined) {
          session.controlJoined = true;
          if (configure) sendControlMessage("session.update", { session: sessionSettings() });
          flushCandidates();
          finish();
          return;
        }
        if (payload.event === "UNAUTHORIZED" && payload.channelName === session.controlChannelName) {
          finish(new Error(payload.payload?.message || "RTC socket join was refused"));
          return;
        }
        if (payload.channelName === session.controlChannelName && typeof payload.event === "string") {
          await handleWireControl(controlMessageToWire(payload));
        }
      }).catch((error) => {
        rejectPendingAnswer(error);
        finish(error);
      });
    };
    socket.onerror = () => finish(new Error("PondSocket signaling connection failed"));
    socket.onclose = (event) => {
      if (session.controlSocket !== socket) return;
      session.controlJoined = false;
      session.controlSocket = null;
      const error = new Error(event.reason || `PondSocket closed with code ${event.code}`);
      if (!session.inBandReady) rejectPendingAnswer(error);
      finish(error);
    };
  });
}

export function closeControlChannel() {
  session.controlSocket?.close();
  session.controlSocket = null;
  session.controlChannelName = null;
  session.controlJoinRequested = false;
  session.controlJoined = false;
  session.pendingCandidates = [];
  const error = new Error("RTC control connection closed");
  rejectPendingAnswer(error);
  finishDataControl(error);
  session.controlMessageChain = Promise.resolve();
}
