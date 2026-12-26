/** Tracks the browser call phase and bounds its rescue and hang-up operations. */

export const CONTROL_LABEL = "vox-control";
export const RESCUE_GRACE_MS = 15_000;
export const RESCUE_RESTART_TIMEOUT_MS = 15_000;
const DISCONNECT_GRACE_MS = 1_000;
const SOCKET_JOIN_TIMEOUT_MS = 4_000;
const RESCUE_BACKOFF_MS = 250;
const HANGUP_DRAIN_MS = 500;
const HANGUP_POLL_MS = 20;
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const now = () => performance.now();

/** A refusal that retrying with another one-time token cannot fix. */
export class ControlRefusal extends Error {}

/** Separates a retryable join conflict from a permanent PondSocket refusal. */
export function socketJoinError(payload) {
  const detail = payload?.message || "RTC socket join was refused";
  return payload?.code === 409 ? new Error(detail) : new ControlRefusal(detail);
}

/** The current call phase, with the timer owned by the phase that needs it. */
export class CallLifecycle {
  phase = { kind: "idle" };

  constructor({ schedule = setTimeout, cancel = clearTimeout } = {}) {
    this.schedule = schedule;
    this.cancel = cancel;
  }

  /** Whether the established data channel can carry signaling. */
  get inBand() {
    return ["active", "degraded", "negotiating", "restarting"].includes(this.phase.kind);
  }

  /** Whether the current media and data channel completed their handoff. */
  get ready() {
    return ["active", "degraded", "negotiating"].includes(this.phase.kind);
  }

  /** Enters a phase and cancels any disconnect timer from the previous phase. */
  enter(kind) {
    if (this.phase.kind === "degraded") this.cancel(this.phase.timer);
    this.phase = { kind };
    return this.phase;
  }

  /** Accepts a ready event only while this call is live. */
  handoff() {
    if (["idle", "closing"].includes(this.phase.kind)) return false;
    this.enter("active");
    return true;
  }

  /** Starts rescue on failure, or after a short disconnect that does not recover. */
  pathChanged(state, rescue, onFailure) {
    if (state === "connected" || state === "completed") {
      if (this.phase.kind === "degraded") this.enter(this.phase.resume);
      return;
    }
    if (!this.inBand) return;
    if (state === "failed") return this.rescue(rescue, onFailure);
    if (state === "disconnected" && this.phase.kind !== "degraded") {
      const resume = this.phase.kind;
      const phase = this.enter("degraded");
      phase.resume = resume;
      phase.timer = this.schedule(() => {
        if (this.phase === phase) this.rescue(rescue, onFailure);
      }, DISCONNECT_GRACE_MS);
    }
  }

  /** Runs at most one rescue and confines cleanup to the phase that started it. */
  rescue(attempt, onFailure) {
    if (!this.inBand) return undefined;
    const phase = this.enter("rescuing");
    const current = () => this.phase === phase;
    return Promise.resolve().then(() => current() && attempt(current)).catch(async (error) => {
      if (current()) await onFailure(error);
    });
  }
}

/** Retries transport failures until grace expires, or until a joined restart runs out of time. */
export async function runRescue({ current, join, restart, cleanup, clock = now, sleep = delay }) {
  let expires = clock() + RESCUE_GRACE_MS;
  let joined = false;
  let lastCause;
  const remaining = () => Math.max(1, Math.ceil(expires - clock()));
  while (current() && clock() < expires) {
    cleanup();
    try {
      await join(remaining, SOCKET_JOIN_TIMEOUT_MS);
      if (!current()) return;
      if (!joined) {
        joined = true;
        expires = clock() + RESCUE_RESTART_TIMEOUT_MS;
      }
      await restart(remaining);
      return;
    } catch (cause) {
      if (!current()) return;
      if (cause instanceof ControlRefusal) {
        cleanup();
        throw cause;
      }
      lastCause = cause;
      if (clock() < expires) await sleep(Math.min(RESCUE_BACKOFF_MS, remaining()));
    }
  }
  if (!current()) return;
  cleanup();
  throw new Error("RTC rescue window elapsed", { cause: lastCause });
}

/** Sends hang-up and lets the open data channel drain before the peer is closed. */
export async function deliverHangup(channel, fallback, { clock = now, sleep = delay } = {}) {
  const payload = { reason: "browser_disconnected" };
  if (channel?.readyState !== "open") return fallback("rtc.close", payload);
  try {
    channel.send(JSON.stringify({ control: true, event: "rtc.close", payload }));
  } catch {
    return fallback("rtc.close", payload);
  }
  const expires = clock() + HANGUP_DRAIN_MS;
  while (channel.readyState === "open" && channel.bufferedAmount > 0 && clock() < expires) {
    await sleep(Math.min(HANGUP_POLL_MS, expires - clock()));
  }
  return true;
}
