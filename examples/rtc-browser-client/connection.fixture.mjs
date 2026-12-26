/** Browser and RTC fixtures for exercising the real connection lifecycle. */
import { CallLifecycle, CONTROL_LABEL } from "./rtc-lifecycle.mjs";

const SESSION_ID = "rtc_fixture";
const SOCKET_URL = "ws://localhost:11435/v1/socket";
const CHANNEL_NAME = `/rtc/${SESSION_ID}`;
const WEBSOCKET_CLOSED = 3;
const nodes = new Map();
const element = () => ({ value: "", textContent: "", style: {}, dataset: {}, children: [], append() {}, prepend() {} });
globalThis.document = {
  querySelector(name) {
    if (!nodes.has(name)) nodes.set(name, element());
    return nodes.get(name);
  },
  createElement: element
};
globalThis.window = { location: { origin: "https://app.example" } };
Object.defineProperty(globalThis, "navigator", {
  configurable: true,
  value: { mediaDevices: { getUserMedia: async () => ({ getTracks: () => [], getAudioTracks: () => [] }) } }
});

const { connect, disconnect } = await import("./connection.js");
const { session } = await import("./session.js");


class FakeChannel {
  readyState = "open";
  bufferedAmount = 0;
  label = CONTROL_LABEL;

  constructor(onSend) { this.onSend = onSend; }
  send(text) { this.onSend(JSON.parse(text)); }
  receive(event, payload = event === "rtc.control.ready" ? { generation: session.negotiationGeneration } : {}) {
    this.onmessage({ data: JSON.stringify({ control: true, event, payload }) });
  }
  close() {
    if (this.readyState === "closed") return;
    this.readyState = "closed";
    this.onclose?.();
  }
}

class FakePeer {
  signalingState = "stable";
  iceConnectionState = "connected";
  iceGatheringState = "complete";
  closed = false;
  offered = 0;
  nextUsername = "initial";

  createDataChannel() {
    this.channel = new FakeChannel((frame) => {
      if (frame.event === "rtc.offer") {
        this.channel.receive("rtc.answer", { answer: { type: "answer", sdp: "fixture" }, generation: frame.payload.generation });
      }
    });
    return this.channel;
  }

  async createOffer() {
    this.offered++;
    await this.offerGate;
    return { type: "offer", sdp: `a=ice-ufrag:${this.nextUsername}` };
  }
  async setLocalDescription(offer) {
    this.signalingState = offer.type === "rollback" ? "stable" : "have-local-offer";
    this.localDescription = this.currentLocalDescription = offer;
  }
  async addIceCandidate() {}
  async setRemoteDescription(answer) {
    this.signalingState = "stable";
    this.remoteDescription = answer;
  }
  close() { this.closed = true; }
  ice(state) {
    this.iceConnectionState = state;
    this.oniceconnectionstatechange();
  }
}

class FakeSocket {
  static OPEN = 1;
  readyState = FakeSocket.OPEN;

  constructor(url, protocols, refusal) {
    this.protocols = protocols;
    this.refusal = refusal;
    queueMicrotask(() => { if (this.readyState === FakeSocket.OPEN) this.receive({ action: "CONNECT", event: "CONNECTION" }); });
  }
  receive(message) { this.onmessage({ data: JSON.stringify({ channelName: CHANNEL_NAME, ...message }) }); }
  send(text) {
    const message = JSON.parse(text);
    if (message.action === "JOIN_CHANNEL") {
      if (this.refusal) this.receive({ event: "UNAUTHORIZED", payload: this.refusal });
      else this.receive({ event: "ACKNOWLEDGE" });
    }
    if (message.event === "rtc.offer") {
      this.receive({ event: "rtc.answer", payload: { generation: message.payload.generation, answer: { type: "answer", sdp: "fixture" } } });
      session.dataChannel.receive("rtc.control.ready");
      session.controlMessageChain.then(() => this.close());
    }
  }
  close() {
    if (this.readyState !== FakeSocket.OPEN) return;
    this.readyState = WEBSOCKET_CLOSED;
    this.onclose({ code: 1000 });
  }
}

/** Installs a sequence of fake socket responses. */
function stubSockets(t, responses = []) {
  const sockets = [];
  t.mock.method(globalThis, "WebSocket", function (url, protocols) {
    const socket = new FakeSocket(url, protocols, responses[sockets.length]);
    sockets.push(socket);
    return socket;
  });
  return sockets;
}

/** Connects through the browser client with fake media devices and signaling. */
async function startCall(t, responses = []) {
  session.lifecycle = new CallLifecycle();
  const peers = [];
  const sockets = stubSockets(t, responses);
  t.mock.method(globalThis, "RTCPeerConnection", function () {
    const peer = new FakePeer();
    peers.push(peer);
    return peer;
  });
  document.querySelector("#httpBase").value = "http://localhost:11435";
  t.mock.method(globalThis, "fetch", async () => Response.json({ session_id: SESSION_ID, ice_servers: [] }));
  t.after(() => disconnect());
  await connect();
  return { peer: peers[0], peers, sockets };
}

globalThis.RTCPeerConnection ??= FakePeer;

document.querySelector("#assistantAudio").play = async () => {};

/** Simulates a dropped socket after SDP but before the ready notification. */
function loseNextSocketAfterAnswer(t, afterAnswer = () => {}) {
  const send = FakeSocket.prototype.send;
  let drop = true;
  t.mock.method(FakeSocket.prototype, "send", function (text) {
    const { event, payload } = JSON.parse(text);
    if (!drop || event !== "rtc.offer") return send.call(this, text);
    drop = false;
    this.receive({ event: "rtc.answer", payload: { generation: payload.generation, answer: { type: "answer", sdp: "fixture" } } });
    afterAnswer(this);
    setImmediate(() => this.close());
  });
}

export {
  disconnect, FakePeer, loseNextSocketAfterAnswer, session, SESSION_ID, SOCKET_URL,
  startCall, stubSockets, WEBSOCKET_CLOSED
};
