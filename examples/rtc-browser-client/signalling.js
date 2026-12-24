/** PondSocket control channel signalling and ICE candidate delivery. */

import { setControlsEnabled } from "./controls.js";
import { apiKeyInput, httpBaseInput, sttModelInput, ttsModelInput, turnDetectorInput, turnPreviewsInput, turnProfileInput, voiceInput } from "./elements.js";
import { handleWireEvent } from "./events.js";
import { log, timeline } from "./log.js";
import { session } from "./session.js";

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
  return sendControlSocketEnvelope("BROADCAST", event, payload);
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

function wsBase(httpBase) {
  const url = new URL(httpBase);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  return url.toString().replace(/\/$/, "");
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
  if (!session.controlJoined) return;
  const candidates = session.pendingCandidates;
  session.pendingCandidates = [];
  for (const candidate of candidates) {
    sendOrQueueCandidate(candidate);
  }
}

export function waitForAnswer(generation) {
  return new Promise((resolve, reject) => {
    session.answerWaiter = { generation, resolve, reject };
  });
}

export function rejectPendingAnswer(error) {
  if (!session.answerWaiter) return;
  session.answerWaiter.reject(error);
  session.answerWaiter = null;
}

async function handleControlSocketMessage(payload, joined) {
  log("socket", payload);

  if (payload.action === "CONNECT" && payload.event === "CONNECTION") {
    timeline("socket.connected");
    sendControlJoin();
    return;
  }

  if (payload.event === "ACKNOWLEDGE" && payload.channelName === session.controlChannelName) {
    session.controlJoined = true;
    timeline("socket.joined", { state: session.controlChannelName });
    sendControlMessage("session.update", {
      session: {
        stt_model: sttModelInput.value,
        tts_model: ttsModelInput.value,
        voice: voiceInput.value,
        turn_profile: turnProfileInput.value,
        vad_backend: "silero",
        turn_detector: turnDetectorInput.value,
        ...(turnPreviewsInput.checked ? { turn_previews: true } : {})
      }
    });
    flushCandidates();
    setControlsEnabled(true);
    joined();
    return;
  }

  if (payload.channelName !== session.controlChannelName || typeof payload.event !== "string") {
    return;
  }

  const event = controlMessageToWire(payload);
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

export function openControlChannel() {
  return new Promise((resolve, reject) => {
    session.controlChannelName = `/rtc/${session.sessionId}`;
    session.controlJoined = false;
    session.controlJoinRequested = false;
    const socketUrl = new URL(`${wsBase(httpBaseInput.value)}/v1/socket`);
    if (apiKeyInput.value.trim()) socketUrl.searchParams.set("api_key", apiKeyInput.value.trim());
    session.controlSocket = new WebSocket(socketUrl.toString());
    session.controlSocket.onmessage = (event) => {
      const payload = JSON.parse(event.data);
      session.controlMessageChain = session.controlMessageChain
        .then(() => handleControlSocketMessage(payload, resolve))
        .catch((error) => {
          log("socket.message_error", { message: error.message });
          rejectPendingAnswer(error);
          reject(error);
        });
    };
    session.controlSocket.onopen = () => {
      log("socket.open", { path: "/v1/socket" });
    };
    session.controlSocket.onerror = () => {
      const error = new Error("PondSocket signaling connection failed");
      log("socket.error", { path: "/v1/socket" });
      timeline("socket.error");
      rejectPendingAnswer(error);
      reject(error);
    };
    session.controlSocket.onclose = (event) => {
      const error = new Error(event.reason || `PondSocket closed with code ${event.code}`);
      log("socket.close", { code: event.code, reason: event.reason });
      timeline("socket.close", { code: event.code });
      rejectPendingAnswer(error);
      if (!session.controlJoined) reject(error);
    };
  });
}

/**
 * Tells a joined backend the browser is leaving, closes the control socket and
 * resets the control channel state: queued candidates are dropped, and a
 * pending answer waiter is discarded without being settled.
 */
export function closeControlChannel() {
  if (session.controlJoined) sendControlMessage("rtc.close", { reason: "browser_disconnected" });
  if (session.controlSocket && session.controlSocket.readyState === WebSocket.OPEN) session.controlSocket.close();
  session.controlSocket = null;
  session.controlChannelName = null;
  session.controlJoinRequested = false;
  session.controlJoined = false;
  session.pendingCandidates = [];
  session.answerWaiter = null;
  session.controlMessageChain = Promise.resolve();
}
