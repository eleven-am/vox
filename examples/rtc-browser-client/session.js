/** Mutable state shared across the modules of the RTC browser client. */

import { CallLifecycle } from "./rtc-lifecycle.mjs";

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
  negotiationGeneration: 0,
  controlMessageChain: Promise.resolve(),
  answerWaiter: null,
  dataControlWaiter: null,
  assistantSpeaking: false,
};
