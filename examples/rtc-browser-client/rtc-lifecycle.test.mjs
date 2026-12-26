import assert from "node:assert/strict";
import test from "node:test";

import {
  CallLifecycle, DISCONNECT_GRACE_MS, Phase, RESCUE_GRACE_MS,
  RESCUE_RESTART_TIMEOUT_MS, runRescue, SOCKET_JOIN_TIMEOUT_MS
} from "./rtc-lifecycle.mjs";

class FakeClock {
  time = 0;
  timers = new Map();

  schedule = (callback, ms) => {
    const timer = Symbol();
    this.timers.set(timer, { at: this.time + ms, callback });
    return timer;
  };

  cancel = (timer) => this.timers.delete(timer);
  now = () => this.time;
  sleep = async (ms) => this.advance(ms);

  advance(ms) {
    this.time += ms;
    for (const [timer, task] of this.timers) {
      if (task.at <= this.time) {
        this.timers.delete(timer);
        task.callback();
      }
    }
  }
}

class FakePeer {
  constructor(lifecycle, rescue) {
    this.oniceconnectionstatechange = () => lifecycle.pathChanged(this.iceConnectionState, rescue, assert.fail);
  }

  transition(state) {
    this.iceConnectionState = state;
    return this.oniceconnectionstatechange();
  }
}

function liveCall(clock) {
  const lifecycle = new CallLifecycle(clock);
  lifecycle.enter(Phase.setup());
  lifecycle.handoff();
  return lifecycle;
}

test("a transient ICE disconnect recovers without opening a socket", async () => {
  const clock = new FakeClock();
  const lifecycle = liveCall(clock);
  const peer = new FakePeer(lifecycle, () => assert.fail("transient ICE loss started rescue"));
  peer.transition("disconnected");
  assert.equal(lifecycle.phase.kind, "degraded");
  clock.advance(DISCONNECT_GRACE_MS / 2);
  peer.transition("connected");
  clock.advance(DISCONNECT_GRACE_MS);
  assert.equal(lifecycle.phase.kind, "active");
  assert.equal(clock.timers.size, 0);
});

test("an ICE failure starts one rescue", async () => {
  const clock = new FakeClock();
  const lifecycle = liveCall(clock);
  let attempts = 0;
  const peer = new FakePeer(lifecycle, () => { attempts += 1; });
  peer.transition("disconnected");
  const running = peer.transition("failed");
  peer.transition("failed");
  clock.advance(DISCONNECT_GRACE_MS);
  await running;
  assert.equal(attempts, 1);
});

test("closing the call invalidates the running rescue", async () => {
  const lifecycle = liveCall(new FakeClock());
  let current;
  const peer = new FakePeer(lifecycle, (check) => { current = check; });
  await peer.transition("failed");
  lifecycle.enter(Phase.closing());
  assert.equal(current(), false);
});

test("finishing negotiation during a disconnect restores active on recovery", () => {
  const clock = new FakeClock();
  const lifecycle = liveCall(clock);
  const negotiating = lifecycle.enter(Phase.negotiating());
  const peer = new FakePeer(lifecycle, assert.fail);
  peer.transition("disconnected");
  lifecycle.finishNegotiation(negotiating);
  peer.transition("completed");
  assert.equal(lifecycle.phase.kind, "active");
});

test("a sustained ICE disconnect starts rescue after the observation window", async () => {
  const clock = new FakeClock();
  const lifecycle = liveCall(clock);
  let attempts = 0;
  const peer = new FakePeer(lifecycle, () => { attempts += 1; });
  peer.transition("disconnected");
  assert.equal(attempts, 0);
  clock.advance(DISCONNECT_GRACE_MS);
  await Promise.resolve();
  assert.equal(attempts, 1);
});

test("a failed socket retry stops at grace and keeps the last cause", async () => {
  const clock = new FakeClock();
  const socketError = new Error("socket did not connect");
  let sockets = 0;
  let open = false;
  await assert.rejects(runRescue({
    current: () => true,
    join: async () => { sockets += 1; open = true; throw socketError; },
    restart: assert.fail,
    cleanup: () => { open = false; },
    clock: clock.now,
    sleep: clock.sleep
  }), (error) => error.cause === socketError);
  assert.equal(clock.time, RESCUE_GRACE_MS);
  assert.equal(open, false);
  assert.ok(sockets > 1);
});

test("a late accepted join gets a new bounded restart budget", async () => {
  const clock = new FakeClock();
  let budget;
  await runRescue({
    current: () => true,
    join: async (remaining, socketTimeout) => {
      assert.equal(remaining(), RESCUE_GRACE_MS);
      assert.equal(socketTimeout, SOCKET_JOIN_TIMEOUT_MS);
      clock.advance(RESCUE_GRACE_MS - 1);
    },
    restart: async (remaining) => { budget = remaining(); },
    cleanup: () => {},
    clock: clock.now,
    sleep: clock.sleep
  });
  assert.equal(budget, RESCUE_RESTART_TIMEOUT_MS);
});

test("duplicate ready cannot cancel an ongoing disconnect timer", async () => {
  const clock = new FakeClock();
  const lifecycle = liveCall(clock);
  let attempts = 0;
  const peer = new FakePeer(lifecycle, () => { attempts += 1; });
  peer.transition("disconnected");
  assert.equal(lifecycle.handoff(), false);
  clock.advance(DISCONNECT_GRACE_MS);
  await Promise.resolve();
  assert.equal(attempts, 1);
});
