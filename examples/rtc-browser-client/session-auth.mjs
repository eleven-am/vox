/** Opens a local RTC session or obtains a session and socket credential from the app backend. */

import { ControlRefusal } from "./rtc-lifecycle.mjs";

const LOOPBACK_HOSTS = new Set(["localhost", "127.0.0.1", "[::1]"]);
const VOX_PROTOCOL = "vox.v1";
const ISIS_SOCKET_PREFIX = "isis.socket.";

function bareVoxOrigin(value) {
  const url = new URL(value);
  if (url.username || url.password || url.pathname !== "/" || url.search || url.hash) {
    throw new Error("Vox needs an origin without credentials or a path");
  }
  return url;
}

function loopbackVoxOrigin(value) {
  const url = bareVoxOrigin(value);
  if (!LOOPBACK_HOSTS.has(url.hostname) || !["http:", "https:"].includes(url.protocol)) {
    throw new Error("Protected Vox needs an application backend");
  }
  return url.origin;
}

function publicVoxOrigin(value) {
  const url = bareVoxOrigin(value);
  if (url.protocol !== "https:") {
    throw new Error("The backend must return an HTTPS Vox origin");
  }
  return url.origin;
}

function appBackend(path) {
  const pageOrigin = window.location.origin;
  const endpoint = new URL(path, pageOrigin);
  if (endpoint.origin !== pageOrigin || endpoint.username || endpoint.password) {
    throw new Error("The application backend must be on the page’s origin");
  }
  return endpoint;
}

async function postSession(endpoint, { credentials, body = {}, timeoutMs }) {
  const response = await fetch(endpoint, {
    method: "POST",
    headers: { "content-type": "application/json" },
    credentials,
    cache: "no-store",
    redirect: "error",
    body: JSON.stringify(body),
    signal: timeoutMs === undefined ? undefined : AbortSignal.timeout(timeoutMs)
  });
  if (!response.ok) {
    const message = `Session setup failed (${response.status})`;
    if ([401, 403, 404].includes(response.status)) throw new ControlRefusal(message);
    throw new Error(message);
  }
  return response.json();
}

function controlSocketUrl(origin) {
  const url = new URL("/v1/socket", origin);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  return url.href;
}

/** Creates an RTC session on an open loopback Vox server. */
export async function createLocalSession(httpBase, timeoutMs) {
  const origin = loopbackVoxOrigin(httpBase);
  const session = await postSession(new URL("/v1/rtc/sessions", origin), { credentials: "omit", timeoutMs });
  return { session, socketUrl: controlSocketUrl(origin), socketToken: null };
}

function requireSocketToken(token) {
  if (typeof token !== "string" || !token) {
    throw new Error("The application backend did not return a socket token");
  }
  return token;
}

/** Gets an RTC session and a one-time socket credential from the application backend. */
export async function createBackendSession(backendPath, timeoutMs) {
  const { socket_token: token, vox_origin: origin, ...session } =
    await postSession(appBackend(backendPath), { credentials: "same-origin", timeoutMs });
  const socketToken = requireSocketToken(token);
  return { session, socketUrl: controlSocketUrl(publicVoxOrigin(origin)), socketToken };
}

/** Requests a fresh socket credential for an existing RTC session. */
export async function rescueSocketToken(backendPath, sessionId, timeoutMs) {
  if (!backendPath) return null;
  const response = await postSession(appBackend(backendPath), {
    credentials: "same-origin",
    body: { session_id: sessionId },
    timeoutMs
  });
  return requireSocketToken(response.socket_token);
}

/** Offers the application protocol and, for protected calls, a fresh ISIS socket credential. */
export function openRtcSocket(url, socketToken) {
  const protocols = [VOX_PROTOCOL];
  if (socketToken) protocols.push(`${ISIS_SOCKET_PREFIX}${socketToken}`);
  try {
    return new WebSocket(url, protocols);
  } catch (cause) {
    throw new Error("Could not open the Vox control socket", { cause });
  }
}
