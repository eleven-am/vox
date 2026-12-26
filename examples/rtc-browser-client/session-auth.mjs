/** Opens a local RTC session or obtains a session and socket credential from the app backend. */

const LOOPBACK_HOSTS = new Set(["localhost", "127.0.0.1", "[::1]"]);

function voxOrigin(value, local) {
  const url = new URL(value);
  const localHost = LOOPBACK_HOSTS.has(url.hostname);
  if (url.username || url.password || url.pathname !== "/" || url.search || url.hash) {
    throw new Error("Vox needs an origin without credentials or a path");
  }
  if (local ? !localHost || !["http:", "https:"].includes(url.protocol) : url.protocol !== "https:") {
    throw new Error(local ? "Protected Vox needs an application backend" : "The backend must return an HTTPS Vox origin");
  }
  return url.origin;
}

/** Gets the RTC bootstrap and socket destination through the selected backend. */
export async function createRtcSession(httpBase, backendPath) {
  const pageOrigin = window.location.origin;
  let endpoint;
  if (backendPath) {
    endpoint = new URL(backendPath, pageOrigin);
    if (endpoint.origin !== pageOrigin || endpoint.username || endpoint.password) {
      throw new Error("The application backend must be on the page’s origin");
    }
  } else {
    endpoint = new URL("/v1/rtc/sessions", voxOrigin(httpBase, true));
  }

  const response = await fetch(endpoint, {
    method: "POST",
    headers: { "content-type": "application/json" },
    credentials: backendPath ? "same-origin" : "omit",
    cache: "no-store",
    redirect: "error",
    body: "{}"
  });
  if (!response.ok) {
    throw new Error(`Session setup failed (${response.status})`);
  }

  const { socket_token: socketToken, vox_origin: publicOrigin, ...session } = await response.json();
  if (backendPath && (typeof socketToken !== "string" || !socketToken)) {
    throw new Error("The application backend did not return a socket token");
  }
  const socketUrl = new URL("/v1/socket", backendPath ? voxOrigin(publicOrigin, false) : endpoint.origin);
  socketUrl.protocol = socketUrl.protocol === "https:" ? "wss:" : "ws:";
  return { session, socketUrl: socketUrl.href, socketToken: backendPath ? socketToken : null };
}

/** Offers vox.v1 and, for protected calls, a fresh ISIS socket credential. */
export function openRtcSocket(url, socketToken) {
  const protocols = ["vox.v1"];
  if (socketToken) protocols.push(`isis.socket.${socketToken}`);
  try {
    return new WebSocket(url, protocols);
  } catch {
    throw new Error("Could not open the Vox control socket");
  }
}
