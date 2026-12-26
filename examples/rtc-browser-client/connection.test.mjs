import assert from "node:assert/strict";
import test from "node:test";

import {
  BROWSER_DISCONNECTED, ControlRefusal, DISCONNECT_GRACE_MS,
  HANGUP_POLL_MS, RESCUE_BACKOFF_MS, RESCUE_RESTART_TIMEOUT_MS, runRescue, SOCKET_JOIN_TIMEOUT_MS
} from "./rtc-lifecycle.mjs";
import { rescueSocketToken } from "./session-auth.mjs";

import {
  disconnect, FakePeer, loseNextSocketAfterAnswer, session, SESSION_ID, SOCKET_URL,
  startCall, stubSockets, WEBSOCKET_CLOSED
} from "./connection.fixture.mjs";

const { closeControlChannel, openControlChannel } = await import("./signalling.js");

test("disconnect hands off hang-up before closing the current peer", async (t) => {
  const { peer } = await startCall(t);
  const events = [];
  peer.channel.onSend = ({ event, payload }) => {
    events.push(event);
    assert.equal(payload.reason, BROWSER_DISCONNECTED);
    peer.channel.bufferedAmount = 1;
    setTimeout(() => { peer.channel.bufferedAmount = 0; events.push("drained"); }, HANGUP_POLL_MS);
  };
  peer.close = () => { events.push("peer closed"); };
  await disconnect();
  assert.deepEqual(events, ["rtc.close", "drained", "peer closed"]);
});

test("disconnect reports a hang-up that neither transport can deliver", async (t) => {
  const { peer, sockets } = await startCall(t);
  sockets[0].close();
  peer.channel.close();
  await disconnect();
  assert.match(document.querySelector("#log").textContent, /hang-up could not be sent/);
});

test("closing a connecting control socket rejects the pending join immediately", async (t) => {
  stubSockets(t);
  session.sessionId = SESSION_ID;
  const result = openControlChannel(SOCKET_URL, null, SOCKET_JOIN_TIMEOUT_MS);
  closeControlChannel();
  await assert.rejects(result, /RTC control connection closed/);
});

function rescueThroughSocket(t, { refusals = [], response, sleep } = {}) {
  const sockets = stubSockets(t, refusals);
  let requests = 0;
  const tokens = t.mock.method(globalThis, "fetch", async () => {
    requests += 1;
    return response ?? Response.json({ socket_token: `token-${requests}` });
  });
  session.sessionId = SESSION_ID;
  t.after(closeControlChannel);
  const rescue = runRescue({
    current: () => true,
    join: async (_, timeout) => openControlChannel(SOCKET_URL, await rescueSocketToken("/rtc", SESSION_ID, timeout), timeout),
    restart: async () => {},
    cleanup: closeControlChannel,
    sleep
  });
  return { rescue, sockets, tokens };
}

for (const code of [401, 403, 404, undefined]) {
  test(`a PondSocket decline (${code ?? "no code"}) stops fresh token requests`, async (t) => {
    const { rescue, sockets, tokens } = rescueThroughSocket(t, { refusals: [{ code, message: "join refused" }] });
    await assert.rejects(rescue, ControlRefusal);
    assert.equal(tokens.mock.callCount(), 1);
    assert.equal(sockets[0].readyState, WEBSOCKET_CLOSED);
  });
}

test("a backend denial stops rescue before opening a socket", async (t) => {
  const { rescue, sockets, tokens } = rescueThroughSocket(t, { response: new Response(null, { status: 403 }) });
  await assert.rejects(rescue, ControlRefusal);
  assert.equal(tokens.mock.callCount(), 1);
  assert.equal(sockets.length, 0);
});

test("a PondSocket conflict retries with a fresh token", async (t) => {
  const { rescue, sockets } = rescueThroughSocket(t, {
    refusals: [{ code: 409, message: "not ready" }],
    sleep: async (ms) => assert.equal(ms, RESCUE_BACKOFF_MS),
  });
  await rescue;
  assert.deepEqual(sockets.map(({ protocols }) => protocols[1]), ["isis.socket.token-1", "isis.socket.token-2"]);
});

test("a recovered ICE path allows the next real renegotiation", async (t) => {
  const { peer, sockets } = await startCall(t);
  let allowOffer;
  peer.offerGate = new Promise((resolve) => { allowOffer = resolve; });
  const negotiating = peer.onnegotiationneeded();
  peer.ice("disconnected");
  peer.ice("connected");
  allowOffer();
  await negotiating;
  await peer.onnegotiationneeded();
  assert.equal(peer.offered, 3);
  assert.equal(sockets.length, 1);
});

test("a persistent ICE disconnect opens just one real rescue socket", async (t) => {
  const { peer, sockets } = await startCall(t);
  const { mock } = t;
  mock.timers.enable({ apis: ["setTimeout"] });
  session.lifecycle.schedule = setTimeout;
  session.lifecycle.cancel = clearTimeout;
  peer.ice("disconnected");
  assert.equal(sockets.length, 1);
  mock.timers.tick(DISCONNECT_GRACE_MS);
  peer.ice("failed");
  await new Promise(setImmediate);
  assert.equal(sockets.length, 2);
});

test("the real renegotiation leaves the old peer open until replacement handoff", async (t) => {
  const { peer, peers } = await startCall(t);
  peer.nextUsername = "replacement";
  const negotiating = peer.onnegotiationneeded();
  await new Promise(setImmediate);
  assert.equal(peers.length, 2);
  assert.equal(peer.closed, false);
  peers[1].channel.receive("rtc.control.ready");
  await negotiating;
  assert.equal(peer.closed, true);
});


test("playback switches to the replacement stream at handoff", async (t) => {
  const { peer, peers } = await startCall(t);
  const oldStream = {};
  const newStream = {};
  peer.ontrack({ track: { kind: "audio" }, streams: [oldStream] });
  peer.nextUsername = "replacement";
  const negotiating = peer.onnegotiationneeded();
  await new Promise(setImmediate);
  peers[1].ontrack({ track: { kind: "audio" }, streams: [newStream] });
  assert.equal(session.remoteStream, oldStream);
  peers[1].channel.receive("rtc.control.ready");
  await negotiating;
  assert.equal(session.remoteStream, newStream);
});


test("a closed old control channel during replacement starts rescue on that peer", async (t) => {
  const { peer, peers, sockets } = await startCall(t);
  peer.nextUsername = "replacement";
  const negotiating = peer.onnegotiationneeded();
  await new Promise(setImmediate);
  assert.equal(peers.length, 2);
  peer.channel.close();
  await negotiating;
  await new Promise(setImmediate);
  assert.equal(peers[1].closed, true);
  assert.equal(session.pc, peer);
  assert.equal(sockets.length, 2);
  assert.equal(peer.iceConnectionState, "connected");
});

test("a transient old ICE disconnect keeps the replacement in flight", async (t) => {
  const { peer, peers, sockets } = await startCall(t);
  t.mock.timers.enable({ apis: ["setTimeout"] });
  session.lifecycle.schedule = setTimeout;
  session.lifecycle.cancel = clearTimeout;
  peer.nextUsername = "replacement";
  const negotiating = peer.onnegotiationneeded();
  await new Promise(setImmediate);

  peer.ice("disconnected");
  t.mock.timers.tick(DISCONNECT_GRACE_MS / 2);
  peer.ice("connected");
  t.mock.timers.tick(DISCONNECT_GRACE_MS);
  assert.equal(peers[1].closed, false);
  assert.equal(sockets.length, 1);
  peers[1].channel.receive("rtc.control.ready");
  await negotiating;
});

test("a sustained old ICE disconnect starts rescue after one grace period", async (t) => {
  const { peer, peers, sockets } = await startCall(t);
  t.mock.timers.enable({ apis: ["setTimeout"] });
  session.lifecycle.schedule = setTimeout;
  session.lifecycle.cancel = clearTimeout;
  peer.nextUsername = "replacement";
  const negotiating = peer.onnegotiationneeded();
  await new Promise(setImmediate);

  peer.ice("disconnected");
  t.mock.timers.tick(DISCONNECT_GRACE_MS - 1);
  assert.equal(sockets.length, 1);
  t.mock.timers.tick(1);
  await negotiating;
  await new Promise(setImmediate);
  assert.equal(peers[1].closed, true);
  assert.equal(session.pc, peer);
  assert.equal(sockets.length, 2);
});

test("rolling back a replacement preserves the old ICE disconnect deadline", async (t) => {
  const { peer, peers, sockets } = await startCall(t);
  t.mock.timers.enable({ apis: ["setTimeout"] });
  session.lifecycle.schedule = setTimeout;
  session.lifecycle.cancel = clearTimeout;
  peer.nextUsername = "replacement";
  const negotiating = peer.onnegotiationneeded();
  await new Promise(setImmediate);

  peer.ice("disconnected");
  t.mock.timers.tick(DISCONNECT_GRACE_MS / 2);
  peers[1].ice("failed");
  await negotiating;
  assert.equal(session.pc, peer);

  t.mock.timers.tick(DISCONNECT_GRACE_MS / 2 - 1);
  assert.equal(sockets.length, 1);
  t.mock.timers.tick(1);
  await new Promise(setImmediate);
  assert.equal(sockets.length, 2);
});

test("a dropped rescue socket after the answer allows a fresh join", async (t) => {
  const { peer, sockets } = await startCall(t);
  loseNextSocketAfterAnswer(t);
  t.mock.timers.enable({ apis: ["setTimeout"] });
  peer.ice("failed");
  await new Promise(setImmediate);
  await new Promise(setImmediate);
  t.mock.timers.tick(RESCUE_BACKOFF_MS);
  await new Promise(setImmediate);
  assert.equal(sockets.length, 3);
  assert.equal(session.lifecycle.ready, true);
});

test("setup socket loss after the answer rescues the same call", async (t) => {
  loseNextSocketAfterAnswer(t);
  const started = startCall(t);
  await new Promise(setImmediate);
  await new Promise(setImmediate);
  assert.equal(session.lifecycle.ready, true);
  const { sockets } = await started;
  assert.equal(sockets.length, 2);
});

test("an old channel cannot complete a replacement handoff", async (t) => {
  const { peer, peers } = await startCall(t);
  peer.nextUsername = "replacement";
  const negotiating = peer.onnegotiationneeded();
  await new Promise(setImmediate);
  peer.channel.receive("rtc.control.ready");
  peers[1].channel.receive("rtc.control.ready", {});
  await new Promise(setImmediate);
  assert.equal(peer.closed, false);
  peers[1].channel.receive("rtc.control.ready");
  await negotiating;
  assert.equal(peer.closed, true);
});

test("a replacement stuck creating an offer cannot outlive the restart budget", async (t) => {
  const { peer, peers } = await startCall(t);
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const create = FakePeer.prototype.createOffer;
  t.mock.method(FakePeer.prototype, "createOffer", function () {
    return this === peer ? create.call(this) : new Promise(() => {});
  });
  peer.nextUsername = "replacement";
  const negotiating = peer.onnegotiationneeded();
  await new Promise(setImmediate);
  t.mock.timers.tick(RESCUE_RESTART_TIMEOUT_MS);
  await new Promise(setImmediate);
  assert.equal(peers[1].closed, true);
  assert.equal(session.pc, peer);
  await negotiating;
});
