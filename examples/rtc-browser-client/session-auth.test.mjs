import assert from "node:assert/strict";
import test from "node:test";

import { createRtcSession, openRtcSocket } from "./session-auth.mjs";

globalThis.window = { location: { origin: "https://app.example" } };
globalThis.WebSocket ??= function () {};

test("the app backend supplies the socket destination and a separate credential", async (t) => {
  t.mock.method(globalThis, "fetch", async (url, request) => {
    assert.equal(url.href, "https://app.example/api/vox/rtc");
    assert.equal(request.credentials, "same-origin");
    assert.equal(request.redirect, "error");
    assert.equal(request.headers.authorization, undefined);
    return Response.json({
      session_id: "rtc_fixture",
      socket_token: "opaque-token",
      vox_origin: "https://vox.example",
      ice_servers: []
    });
  });
  const result = await createRtcSession("https://unused.example", "/api/vox/rtc");
  assert.deepEqual(result, {
    session: { session_id: "rtc_fixture", ice_servers: [] },
    socketToken: "opaque-token",
    socketUrl: "wss://vox.example/v1/socket"
  });
});

test("protected Vox cannot receive a direct browser bootstrap", async () => {
  await assert.rejects(createRtcSession("https://vox.example", ""), /needs an application backend/);
});

test("the browser only requests credentials from its own application", async () => {
  await assert.rejects(
    createRtcSession("https://vox.example", "https://other.example/session"),
    /must be on the page’s origin/
  );
});

test("an open loopback session does not need a credential", async (t) => {
  t.mock.method(globalThis, "fetch", async (url, request) => {
    assert.equal(url.href, "http://127.0.0.1:11435/v1/rtc/sessions");
    assert.equal(request.credentials, "omit");
    return Response.json({ session_id: "rtc_fixture", ice_servers: [] });
  });
  assert.deepEqual(await createRtcSession("http://127.0.0.1:11435", ""), {
    session: { session_id: "rtc_fixture", ice_servers: [] },
    socketToken: null,
    socketUrl: "ws://127.0.0.1:11435/v1/socket"
  });
});

test("the upgrade forwards the token only in the subprotocol offer", (t) => {
  const socket = t.mock.method(globalThis, "WebSocket", function () {});
  openRtcSocket("wss://vox.example/v1/socket", "opaque-token");
  assert.deepEqual(socket.mock.calls[0].arguments, [
    "wss://vox.example/v1/socket",
    ["vox.v1", "isis.socket.opaque-token"]
  ]);
});
