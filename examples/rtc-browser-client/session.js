/** Mutable state shared across the modules of the RTC browser client. */

export const session = {
  pc: null,
  controlSocket: null,
  controlChannelName: null,
  controlJoinRequested: false,
  controlJoined: false,
  dataChannel: null,
  sessionId: null,
  socketTicket: null,
  micStream: null,
  remoteStream: null,
  pendingCandidates: [],
  negotiationGeneration: 0,
  controlMessageChain: Promise.resolve(),
  answerWaiter: null,
  assistantSpeaking: false,
};
