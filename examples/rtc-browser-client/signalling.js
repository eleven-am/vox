/** PondSocket control channel signalling and ICE candidate delivery. */

import { setControlsEnabled } from "./controls.js";
import { sttModelInput, ttsModelInput, turnDetectorInput, turnPreviewsInput, turnProfileInput, voiceInput } from "./elements.js";
import { handleWireEvent } from "./events.js";
import { log, timeline } from "./log.js";
import { openDataControl, session } from "./session.js";
import { openRtcSocket } from "./session-auth.mjs";
import { controlRefusal, ControlSocketLost } from "./rtc-lifecycle.mjs";

const SocketKind = Object.freeze({ WAITING: "waiting", JOINING: "joining", JOINED: "joined" });
const SocketPhase = Object.freeze({
  waiting: () => ({ kind: SocketKind.WAITING }),
  joining: () => ({ kind: SocketKind.JOINING }),
  joined: () => ({ kind: SocketKind.JOINED })
});
const SILERO_VAD = "silero";

function nextRequestId() {
  if (window.crypto && typeof window.crypto.randomUUID === "function") {
    return window.crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

/** Extracts the candidate type used by the diagnostics panel. */
export function candidateType(candidate) {
  if (!candidate) return "end";
  const text = typeof candidate === "string" ? candidate : candidate.candidate || "";
  const match = text.match(/\styp\s([a-z0-9]+)/i);
  return match ? match[1] : "unknown";
}

/** Counts inline ICE candidates in the local offer. */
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
  const control = session.socketControl;
  if (control?.phase.kind !== SocketKind.JOINED || control.socket.readyState !== WebSocket.OPEN) return false;
  control.socket.send(JSON.stringify({ action, channelName: control.channel, requestId: nextRequestId(), event, payload }));
  return true;
}

/** Sends a command on the current control transport. */
export function sendControlMessage(event, payload = {}) {
  const channel = openDataControl();
  if (channel) {
    channel.send(JSON.stringify({ control: true, event, payload }));
    return true;
  }
  return sendSocketCommand(event, payload);
}

/** Sends a command on the attached setup or rescue socket. */
export function sendSocketCommand(event, payload = {}) {
  return sendControlSocketEnvelope("BROADCAST", event, payload);
}

/** Whether the call currently has a usable control transport. */
export function hasControl() {
  return Boolean(openDataControl()) || session.socketControl?.phase.kind === SocketKind.JOINED;
}

function sendControlJoin(control) {
  if (control.phase.kind !== SocketKind.WAITING || control.socket.readyState !== WebSocket.OPEN) return;
  control.phase = SocketPhase.joining();
  control.socket.send(JSON.stringify({
    action: "JOIN_CHANNEL", channelName: control.channel, requestId: nextRequestId(), event: "join", payload: {}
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

/** Retries ICE candidates queued while the control transport was unavailable. */
export function flushCandidates() {
  if (!hasControl()) return;
  const candidates = session.pendingCandidates;
  session.pendingCandidates = [];
  for (const candidate of candidates) {
    sendOrQueueCandidate(candidate);
  }
}

/** Waits for the answer to one negotiation generation. */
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

/** Fails the active answer waiter, if any. */
export function rejectPendingAnswer(error) {
  if (!session.answerWaiter) return;
  session.answerWaiter.reject(error);
  session.answerWaiter = null;
}

/** Waits for Vox to confirm a connected data control path. */
export function waitForDataControl(timeoutMs) {
  if (session.lifecycle.ready) return Promise.resolve();
  if (!session.lifecycle.inBand && !session.socketControl) {
    return Promise.reject(new ControlSocketLost("RTC control socket closed before handoff"));
  }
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
  session.handoffGeneration = null;
  const waiter = session.dataControlWaiter;
  session.dataControlWaiter = null;
  waiter?.finish(error);
}

/** Fails both waiters when a negotiation is interrupted. */
export function rejectNegotiation(error) {
  rejectPendingAnswer(error);
  finishDataControl(error);
}

/** Reads the setup options to send in the initial session update. */
export function sessionSettings() {
  return {
    stt_model: sttModelInput.value,
    tts_model: ttsModelInput.value,
    voice: voiceInput.value,
    turn_profile: turnProfileInput.value,
    vad_backend: SILERO_VAD,
    turn_detector: turnDetectorInput.value,
    ...(turnPreviewsInput.checked ? { turn_previews: true } : {})
  };
}

/** Delivers a data-channel event through the serialized signaling queue. */
export function receiveDataControl(message, channel) {
  session.controlMessageChain = session.controlMessageChain
    .then(() => {
      if (session.dataChannel !== channel && session.lifecycle.prior?.channel !== channel) return;
      return handleWireControl(controlMessageToWire(message), channel);
    })
    .catch((error) => {
      log("datachannel.message_error", { message: error.message });
      rejectPendingAnswer(error);
    });
}

async function handleWireControl(event, channel) {
  const eventGeneration = Number.isInteger(event.generation) ? event.generation : null;
  if (eventGeneration !== null && eventGeneration !== session.negotiationGeneration) {
    log("socket.stale_generation", {
      type: event.type,
      generation: eventGeneration,
      current: session.negotiationGeneration
    });
    return;
  }
  if (event.type === "rtc.control.ready") {
    if (eventGeneration === null || eventGeneration !== session.handoffGeneration) return;
    if (session.lifecycle.prior && channel !== session.dataChannel) return;
    if (!session.lifecycle.handoff()) return;
    finishDataControl();
    flushCandidates();
    setControlsEnabled(true);
    return;
  }
  if (event.type === "rtc.answer") {
    const waiter = session.answerWaiter;
    if (!waiter || waiter.generation !== session.negotiationGeneration) return;
    await session.pc.setRemoteDescription(event.answer);
    if (session.answerWaiter !== waiter) return;
    log("answer", {
      session_id: event.session_id,
      type: event.answer && event.answer.type,
      generation: eventGeneration
    });
    timeline("answer", { session_id: event.session_id });
    waiter.resolve(event);
    session.answerWaiter = null;
    return;
  }
  if (event.type === "rtc.ice_candidate") {
    if (channel && session.lifecycle.phase.kind === "rescuing" && session.handoffGeneration === null) return;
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
    const error = new Error(event.message || "RTC signaling failed");
    rejectPendingAnswer(error);
    finishDataControl(error);
  }
  handleWireEvent(event);
}

/** Interrupts the peer wait when the joined rescue socket goes away. */
export async function waitWhileJoined(pending) {
  const control = session.socketControl;
  if (!control) throw new ControlSocketLost("RTC rescue socket closed");
  await Promise.race([pending, control.closed.promise.then((error) => { throw error; })]);
}

/** Joins the setup or rescue socket within its handshake budget. */
export function openControlChannel(socketUrl, socketToken, timeoutMs) {
  return new Promise((resolve, reject) => {
    const socket = openRtcSocket(socketUrl, socketToken);
    const finish = (error) => {
      clearTimeout(timer);
      if (error) reject(error);
      else resolve();
    };
    const timer = setTimeout(() => {
      finish(new Error("RTC setup or rescue timed out"));
      socket.close();
    }, timeoutMs);
    const control = { phase: SocketPhase.waiting(), closed: Promise.withResolvers(), socket, channel: `/rtc/${session.sessionId}`, finish };
    session.socketControl = control;
    socket.onmessage = (event) => {
      if (session.socketControl !== control) return;
      session.controlMessageChain = session.controlMessageChain.then(async () => {
        if (session.socketControl !== control) return;
        const payload = JSON.parse(event.data);
        if (payload.action === "CONNECT" && payload.event === "CONNECTION") {
          sendControlJoin(control);
          return;
        }
        if (payload.channelName !== control.channel) return;
        if (payload.event === "ACKNOWLEDGE" && control.phase.kind === SocketKind.JOINING) {
          control.phase = SocketPhase.joined();
          flushCandidates();
          finish();
          return;
        }
        if (payload.event === "UNAUTHORIZED") {
          const { code, message } = payload.payload ?? {};
          finish(controlRefusal(code, message || "RTC socket join was refused"));
          return;
        }
        if (typeof payload.event === "string") await handleWireControl(controlMessageToWire(payload));
      }).catch((error) => {
        if (session.socketControl !== control) return;
        rejectPendingAnswer(error);
        finish(error);
      });
    };
    socket.onerror = () => finish(new Error("PondSocket signaling connection failed"));
    socket.onclose = (event) => {
      if (session.socketControl !== control) return;
      session.socketControl = null;
      const error = new ControlSocketLost(event.reason || `PondSocket closed with code ${event.code}`);
      control.closed.resolve(error);
      if (!session.lifecycle.ready) rejectNegotiation(error);
      finish(error);
    };
  });
}

/** Closes the current setup or rescue socket and releases its waiters. */
export function closeControlChannel() {
  const control = session.socketControl;
  session.socketControl = null;
  const error = new Error("RTC control connection closed");
  control?.closed.resolve(error);
  control?.finish(error);
  control?.socket.close();
  session.pendingCandidates = [];
  rejectNegotiation(error);
  session.controlMessageChain = Promise.resolve();
}
