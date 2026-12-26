import { RESCUE_BACKOFF_MS, RESCUE_RESTART_TIMEOUT_MS } from "./rtc-lifecycle.mjs";
import assert from "node:assert/strict";
import test from "node:test";

import { FakePeer, loseNextSocketAfterAnswer, session, startCall } from "./connection.fixture.mjs";

test("setup socket loss while applying the answer still rescues the call", async (t) => {
  loseNextSocketAfterAnswer(t);
  const apply = FakePeer.prototype.setRemoteDescription;
  t.mock.method(FakePeer.prototype, "setRemoteDescription", async function (answer) {
    await new Promise(setImmediate);
    return apply.call(this, answer);
  });
  const { sockets } = await startCall(t);
  assert.equal(sockets.length, 2);
  assert.equal(session.lifecycle.ready, true);
});

test("application messages stay on the original peer until handoff", async (t) => {
  const { sendDataChannelEvent } = await import("./datachannel.js");
  const { peer, peers } = await startCall(t);
  peer.nextUsername = "replacement";
  const negotiating = peer.onnegotiationneeded();
  await new Promise(setImmediate);
  let received;
  peer.channel.onSend = ({ event }) => { received = event; };
  sendDataChannelEvent("status");
  peers[1].channel.receive("rtc.control.ready");
  await negotiating;
  assert.equal(received, "status");
});

test("a duplicate ready cannot cancel rescue during token exchange", async (t) => {
  const { peer } = await startCall(t);
  session.backendPath = "/rtc";
  const token = Promise.withResolvers();
  t.mock.method(globalThis, "fetch", () => token.promise);
  peer.ice("failed");
  peer.channel.receive("rtc.control.ready", { generation: session.negotiationGeneration });
  await new Promise(setImmediate);
  const ready = session.lifecycle.ready;
  token.resolve(Response.json({ socket_token: "rescue" }));
  await new Promise(setImmediate);
  assert.equal(ready, false);
  assert.equal(session.lifecycle.ready, true);
});

for (const operation of ["setRemoteDescription", "addIceCandidate"]) {
  test(`rescue rejoins before ${operation} settles and restarts on the settled peer`, async (t) => {
    const gate = Promise.withResolvers();
    const apply = FakePeer.prototype.setRemoteDescription;
    loseNextSocketAfterAnswer(t, (socket) => {
      socket.receive({ event: "rtc.ice_candidate", payload: { candidate: { candidate: "candidate:fixture" } } });
    });
    let stalled = false;
    const local = FakePeer.prototype.setLocalDescription;
    const rollback = [];
    t.mock.method(FakePeer.prototype, "setLocalDescription", async function (description) {
      if (description.type === "rollback") {
        rollback.push(this.signalingState);
        await gate.promise;
      }
      return local.call(this, description);
    });
    t.mock.method(FakePeer.prototype, operation, async function (value) {
      if (!stalled) {
        stalled = true;
        await gate.promise;
      }
      if (operation === "setRemoteDescription") return apply.call(this, value);
    });
    const connected = startCall(t);
    await new Promise(setImmediate);
    await new Promise(setImmediate);
    const joined = session.socketControl?.phase.kind;
    const pending = !session.lifecycle.ready;
    const offers = session.pc.offered;
    gate.resolve();
    const { sockets } = await connected;
    assert.equal(stalled, true);
    assert.equal(sockets.length, 2);
    assert.equal(joined, "joined");
    assert.equal(pending, true);
    assert.equal(offers, 1);
    assert.deepEqual(rollback, []);
    assert.equal(session.lifecycle.ready, true);
  });
}

async function pendingAnswer(t, responses) {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  loseNextSocketAfterAnswer(t);
  const gate = Promise.withResolvers();
  const apply = FakePeer.prototype.setRemoteDescription;
  t.mock.method(FakePeer.prototype, "setRemoteDescription", async function (answer) {
    await gate.promise;
    return apply.call(this, answer);
  });
  const call = startCall(t, responses);
  await new Promise(setImmediate);
  await new Promise(setImmediate);
  return { call, gate };
}

async function retryJoin(t) {
  await new Promise(setImmediate);
  t.mock.timers.tick(RESCUE_BACKOFF_MS);
  await new Promise(setImmediate);
}

test("a refused join does not discard the pending answer on retry", async (t) => {
  const { call, gate } = await pendingAnswer(t, [null, { code: 409 }]);
  await retryJoin(t);
  const offers = session.pc.offered;
  gate.resolve();
  const { sockets } = await call;
  assert.equal(sockets.length, 3);
  assert.equal(offers, 1);
});

test("a rescue socket lost while awaiting SDP is replaced before SDP settles", async (t) => {
  const { call, gate } = await pendingAnswer(t);
  const first = session.socketControl;
  first.socket.close();
  await retryJoin(t);
  const replacement = session.socketControl;
  gate.resolve();
  await retryJoin(t);
  await call;
  assert.ok(replacement && replacement !== first);
});

test("late peer completion before timer dispatch cannot start a restart offer", async (t) => {
  let now = 0;
  t.mock.method(performance, "now", () => now);
  const { call, gate } = await pendingAnswer(t);
  const peer = session.pc;
  now = RESCUE_RESTART_TIMEOUT_MS + 1;
  gate.resolve();
  await assert.rejects(call, /rescue window elapsed/);
  assert.equal(peer.offered, 1);
});

test("old ICE cannot block the rescue socket during a token request", async (t) => {
  const { peer, sockets } = await startCall(t);
  session.backendPath = "/rtc";
  const token = Promise.withResolvers();
  const candidate = Promise.withResolvers();
  t.mock.method(globalThis, "fetch", () => token.promise);
  t.mock.method(peer, "addIceCandidate", () => candidate.promise);
  peer.ice("failed");
  await new Promise(setImmediate);
  peer.channel.receive("rtc.ice_candidate", { candidate: {}, generation: session.negotiationGeneration });
  token.resolve(Response.json({ socket_token: "rescue" }));
  await new Promise(setImmediate);
  const ready = session.lifecycle.ready;
  candidate.resolve();
  await new Promise(setImmediate);
  assert.equal(sockets.length, 2);
  assert.equal(ready, true);
});
