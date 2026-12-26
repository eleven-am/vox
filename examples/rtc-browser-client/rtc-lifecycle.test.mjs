import assert from "node:assert/strict";
import test from "node:test";

import {
  CallLifecycle, ControlRefusal, deliverHangup, RESCUE_GRACE_MS,
  RESCUE_RESTART_TIMEOUT_MS, runRescue, socketJoinError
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
  lifecycle.enter("setup");
  lifecycle.handoff();
  return lifecycle;
}

test("a transient ICE disconnect recovers without opening a socket", async () => {
  const clock = new FakeClock();
  const lifecycle = liveCall(clock);
  const peer = new FakePeer(lifecycle, () => assert.fail("transient ICE loss started rescue"));
  peer.transition("disconnected");
  assert.equal(lifecycle.phase.kind, "degraded");
  clock.advance(250);
  peer.transition("connected");
  clock.advance(5_000);
  assert.equal(lifecycle.phase.kind, "active");
  assert.equal(clock.timers.size, 0);
});

test("ICE failure starts one rescue, and cleanup invalidates it", async () => {
  const clock = new FakeClock();
  const lifecycle = liveCall(clock);
  let attempts = 0;
  let resume;
  const peer = new FakePeer(lifecycle, async (current) => {
    attempts += 1;
    await new Promise((resolve) => { resume = resolve; });
    assert.equal(current(), false);
  });
  peer.transition("disconnected");
  const running = peer.transition("failed");
  peer.transition("failed");
  clock.advance(5_000);
  await Promise.resolve();
  assert.equal(attempts, 1);
  lifecycle.enter("closing");
  resume();
  await running;
  assert.equal(clock.timers.size, 0);
});

test("a sustained ICE disconnect starts rescue after the observation window", async () => {
  const clock = new FakeClock();
  const lifecycle = liveCall(clock);
  let attempts = 0;
  const peer = new FakePeer(lifecycle, () => { attempts += 1; });
  peer.transition("disconnected");
  assert.equal(attempts, 0);
  clock.advance(2_000);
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
      assert.equal(socketTimeout, 4_000);
      clock.advance(14_000);
    },
    restart: async (remaining) => { budget = remaining(); },
    cleanup: () => {},
    clock: clock.now,
    sleep: clock.sleep
  });
  assert.equal(budget, RESCUE_RESTART_TIMEOUT_MS);
});

class FakeSocket {
  constructor(code) {
    this.code = code;
    this.closed = false;
  }

  join() {
    throw socketJoinError({ code: this.code, message: "join refused" });
  }

  close() {
    this.closed = true;
  }
}

for (const code of [401, 403, undefined]) {
  test(`a permanent socket refusal (${code ?? "UNAUTHORIZED"}) stops token retries`, async () => {
    const clock = new FakeClock();
    let tokens = 0;
    let socket;
    await assert.rejects(runRescue({
      current: () => true,
      join: async () => { tokens += 1; socket = new FakeSocket(code); socket.join(); },
      restart: assert.fail,
      cleanup: () => socket?.close(),
      clock: clock.now,
      sleep: clock.sleep
    }), ControlRefusal);
    assert.equal(tokens, 1);
    assert.equal(clock.time, 0);
    assert.equal(socket.closed, true);
  });
}

test("a 409 join conflict can retry with a new socket and token", async () => {
  const clock = new FakeClock();
  let first;
  let joined = false;
  await runRescue({
    current: () => true,
    join: async () => {
      if (!first) { first = new FakeSocket(409); first.join(); }
      assert.equal(first.closed, true);
    },
    restart: async () => { joined = true; },
    cleanup: () => first?.close(),
    clock: clock.now,
    sleep: clock.sleep
  });
  assert.ok(clock.time > 0);
  assert.equal(joined, true);
});

test("hang-up is delivered before closing the peer", async () => {
  const clock = new FakeClock();
  const events = [];
  const channel = {
    readyState: "open",
    bufferedAmount: 0,
    send(message) {
      events.push(JSON.parse(message).event);
      this.bufferedAmount = message.length;
      clock.schedule(() => { this.bufferedAmount = 0; events.push("drained"); }, 40);
    }
  };
  const peer = { close() { events.push("closed"); } };
  await deliverHangup(channel, assert.fail, { clock: clock.now, sleep: clock.sleep });
  peer.close();
  assert.deepEqual(events, ["rtc.close", "drained", "closed"]);
});
