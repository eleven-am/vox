import assert from "node:assert/strict";
import test from "node:test";

import { createBackendSession, createLocalSession, openRtcSocket, rescueSocketToken } from "./session-auth.mjs";

globalThis.window = { location: { origin: "https://app.example" } };
globalThis.WebSocket ??= function () {};

test("the app backend supplies the socket destination and a separate credential", async (t) => {
  t.mock.method(globalThis, "fetch", async (url, request) => {
    assert.equal(url.href, "https://app.example/api/vox/rtc");
    assert.equal(request.credentials, "same-origin");
    assert.equal(request.redirect, "error");
    assert.equal(request.cache, "no-store");
    assert.ok(request.signal instanceof AbortSignal);
    assert.equal(request.headers.authorization, undefined);
    return Response.json({
      session_id: "rtc_fixture",
      socket_token: "opaque-token",
      vox_origin: "https://vox.example",
      ice_servers: []
    });
  });
  const result = await createBackendSession("/api/vox/rtc", 500);
  assert.deepEqual(result, {
    session: { session_id: "rtc_fixture", ice_servers: [] },
    socketToken: "opaque-token",
    socketUrl: "wss://vox.example/v1/socket"
  });
});

test("protected Vox cannot receive a direct browser bootstrap", async () => {
  await assert.rejects(createLocalSession("https://vox.example"), /needs an application backend/);
});

test("the browser only requests credentials from its own application", async () => {
  await assert.rejects(
    createBackendSession("https://other.example/session"),
    /must be on the page’s origin/
  );
});

test("an open loopback session does not need a credential", async (t) => {
  t.mock.method(globalThis, "fetch", async (url, request) => {
    assert.equal(url.href, "http://127.0.0.1:11435/v1/rtc/sessions");
    assert.equal(request.credentials, "omit");
    assert.equal(request.cache, "no-store");
    assert.ok(request.signal instanceof AbortSignal);
    return Response.json({ session_id: "rtc_fixture", ice_servers: [] });
  });
  assert.deepEqual(await createLocalSession("http://127.0.0.1:11435", 500), {
    session: { session_id: "rtc_fixture", ice_servers: [] },
    socketToken: null,
    socketUrl: "ws://127.0.0.1:11435/v1/socket"
  });
});

test("the backend must return a socket token", async (t) => {
  t.mock.method(globalThis, "fetch", async () => Response.json({
    session_id: "rtc_fixture",
    vox_origin: "https://vox.example"
  }));
  await assert.rejects(createBackendSession("/api/vox/rtc"), /did not return a socket token/);
});

for (const [name, origin, error] of [
  ["HTTP", "http://vox.example", /must return an HTTPS Vox origin/],
  ["a path", "https://vox.example/api", /origin without credentials or a path/],
  ["credentials", "https://user:pass@vox.example", /origin without credentials or a path/]
]) {
  test(`the backend cannot supply a Vox origin with ${name}`, async (t) => {
    t.mock.method(globalThis, "fetch", async () => Response.json({
      session_id: "rtc_fixture",
      socket_token: "opaque-token",
      vox_origin: origin
    }));
    await assert.rejects(createBackendSession("/api/vox/rtc"), error);
  });
}

test("the upgrade forwards the token only in the subprotocol offer", (t) => {
  const socket = t.mock.method(globalThis, "WebSocket", function () {});
  openRtcSocket("wss://vox.example/v1/socket", "opaque-token");
  assert.deepEqual(socket.mock.calls[0].arguments, [
    "wss://vox.example/v1/socket",
    ["vox.v1", "isis.socket.opaque-token"]
  ]);
});

test("a failed WebSocket constructor preserves the cause", (t) => {
  const cause = new TypeError("invalid socket options");
  t.mock.method(globalThis, "WebSocket", function () { throw cause; });
  assert.throws(
    () => openRtcSocket("wss://vox.example/v1/socket", "opaque-token"),
    (error) => error.message === "Could not open the Vox control socket" && error.cause === cause
  );
});

test("rescue requests a new credential for the existing session on each attempt", async (t) => {
  let attempts = 0;
  t.mock.method(globalThis, "fetch", async (url, request) => {
    assert.equal(url.href, "https://app.example/api/vox/rtc");
    assert.deepEqual(JSON.parse(request.body), { session_id: "rtc_fixture" });
    assert.equal(request.credentials, "same-origin");
    assert.equal(request.cache, "no-store");
    assert.ok(request.signal instanceof AbortSignal);
    attempts += 1;
    return Response.json({ socket_token: `opaque-${attempts}` });
  });
  assert.equal(await rescueSocketToken("/api/vox/rtc", "rtc_fixture", 500), "opaque-1");
  assert.equal(await rescueSocketToken("/api/vox/rtc", "rtc_fixture", 500), "opaque-2");
  assert.equal(attempts, 2);
});

test("an open loopback call needs no credential for rescue", async (t) => {
  t.mock.method(globalThis, "fetch", () => assert.fail("unexpected credential request"));
  assert.equal(await rescueSocketToken("", "rtc_fixture", 500), null);
});
