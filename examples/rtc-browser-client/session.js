/** Mutable state shared across the modules of the RTC browser client. */

import { CallLifecycle } from "./rtc-lifecycle.mjs";

/** The current browser call, its transports, and the waiters for signaling replies. */
export const session = {
  pc: null,
  socketControl: null,
  dataChannel: null,
  lifecycle: new CallLifecycle(),
  iceServers: [],
  sessionId: null,
  backendPath: null,
  socketUrl: null,
  micStream: null,
  remoteStream: null,
  pendingCandidates: [],
  handoffGeneration: null,
  negotiationGeneration: 0,
  controlMessageChain: Promise.resolve(),
  answerWaiter: null,
  dataControlWaiter: null,
};

/** The selected data control channel, which stays on the prior peer during replacement. */
export function controlChannel() {
  return session.lifecycle.prior?.channel ?? session.dataChannel;
}

/** The data control channel when it can send a command. */
export function openDataControl() {
  const channel = controlChannel();
  return session.lifecycle.inBand && channel?.readyState === "open" ? channel : null;
}
