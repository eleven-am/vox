/** Tracks the browser call phase and bounds its rescue and hang-up operations. */

export const CONTROL_LABEL = "vox-control";
export const RESCUE_GRACE_MS = 15_000;
export const RESCUE_RESTART_TIMEOUT_MS = 15_000;
export const DISCONNECT_GRACE_MS = 1_000;
export const SOCKET_JOIN_TIMEOUT_MS = 4_000;
export const RESCUE_BACKOFF_MS = 250;
export const HANGUP_DRAIN_MS = 500;
export const HANGUP_POLL_MS = 20;
export const BROWSER_DISCONNECTED = "browser_disconnected";
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const now = () => performance.now();

function timeLeft(end, clock) {
  const ms = end - clock();
  if (ms <= 0) throw new Error("RTC negotiation timed out");
  return Math.ceil(ms);
}

/** Reports the time left in one negotiation, including offer creation. */
export function budget(duration) {
  const end = now() + duration;
  return () => timeLeft(end, now);
}

/** Bounds a browser WebRTC operation that has no built-in timeout. */
export async function withinBudget(operation, remaining) {
  const timeoutMs = remaining();
  let timer;
  const expiry = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error("RTC negotiation timed out")), timeoutMs);
  });
  try {
    const value = await Promise.race([operation(), expiry]);
    remaining();
    return value;
  } finally {
    clearTimeout(timer);
  }
}

/** Loss of the setup or rescue socket before the data channel is ready. */
export class ControlSocketLost extends Error {}

/** A refusal that retrying with another one-time token cannot fix. */
export class ControlRefusal extends Error {}

const Status = Object.freeze({ CLIENT_ERROR: 400, TIMEOUT: 408, CONFLICT: 409, TOO_MANY_REQUESTS: 429, SERVER_ERROR: 500 });

/** Classifies a backend or PondSocket refusal by its status code. */
export function controlRefusal(code, message) {
  const retryable = code === Status.TIMEOUT || code === Status.CONFLICT
    || code === Status.TOO_MANY_REQUESTS || code >= Status.SERVER_ERROR;
  return retryable || (Number.isInteger(code) && code < Status.CLIENT_ERROR)
    ? new Error(message)
    : new ControlRefusal(message);
}

/** Constructors for the call phases and the data each phase owns. */
export const Phase = Object.freeze({
  idle: () => ({ kind: "idle" }),
  setup: () => ({ kind: "setup" }),
  active: () => ({ kind: "active" }),
  degraded: (resume, timer, onLost) => ({ kind: "degraded", resume, timer, onLost }),
  negotiating: () => ({ kind: "negotiating" }),
  restarting: (prior, abort) => ({ kind: "restarting", prior, abort }),
  rescuing: () => ({ kind: "rescuing" }),
  closing: () => ({ kind: "closing" })
});

function capabilities(phase) {
  switch (phase.kind) {
    case "idle":
    case "closing":
      return { live: false, inBand: false, ready: false };
    case "setup":
    case "rescuing":
      return { live: true, inBand: false, ready: false };
    case "active":
    case "negotiating":
      return { live: true, inBand: true, ready: true };
    case "degraded":
      return capabilities(phase.resume);
    case "restarting":
      return { live: true, inBand: true, ready: false };
    default:
      throw new Error(`Unknown RTC phase: ${phase.kind}`);
  }
}

/** The current call phase, with the timer owned by the phase that needs it. */
export class CallLifecycle {
  phase = Phase.idle();

  /** Creates the lifecycle with an injectable timer for disconnect detection. */
  constructor({ schedule = setTimeout, cancel = clearTimeout } = {}) {
    this.schedule = schedule;
    this.cancel = cancel;
  }

  /** Whether the established data channel can carry signaling. */
  get inBand() {
    return capabilities(this.phase).inBand;
  }

  /** Whether the current media and data channel completed their handoff. */
  get ready() {
    return capabilities(this.phase).ready;
  }

  /** Enters a phase and cancels any disconnect timer from the previous phase. */
  enter(phase) {
    if (this.phase.kind === "degraded") this.cancel(this.phase.timer);
    this.phase = phase;
    return phase;
  }

  get #underlyingPhase() {
    return this.phase.kind === "degraded" ? this.phase.resume : this.phase;
  }

  /** The old peer and data channel kept live during replacement. */
  get prior() {
    const phase = this.#underlyingPhase;
    return phase.kind === "restarting" ? phase.prior : null;
  }

  /** Interrupts an in-band replacement whose old or new connection failed. */
  interruptReplacement(error) {
    const phase = this.#underlyingPhase;
    if (phase.kind === "restarting") phase.abort.abort(error);
  }

  /** Whether this operation still owns the call during a transient disconnect. */
  isCurrent(phase) {
    return this.#underlyingPhase === phase;
  }

  /** Changes the operation on the same path without resetting its disconnect timer. */
  continueOnPath(phase) {
    if (this.phase.kind !== "degraded") return this.enter(phase);
    this.phase = Phase.degraded(phase, this.phase.timer, this.phase.onLost);
    return phase;
  }

  /** Releases a negotiation without cancelling ongoing disconnect detection. */
  finishNegotiation(phase) {
    if (this.isCurrent(phase)) this.continueOnPath(Phase.active());
  }

  /** Accepts a ready event only while this call is live. */
  handoff() {
    if (!capabilities(this.phase).live || this.ready) return false;
    this.enter(Phase.active());
    return true;
  }

  /** Observes the same disconnect grace while carrying the call or a replacement. */
  observePath(state, onLost) {
    if (state === "connected" || state === "completed") {
      if (this.phase.kind === "degraded") this.enter(this.phase.resume);
      return;
    }
    if (!this.inBand) return;
    if (state === "failed" || state === "closed") return onLost();
    if (state !== "disconnected") return;
    if (this.phase.kind === "degraded") {
      this.phase = Phase.degraded(this.phase.resume, this.phase.timer, onLost);
      return;
    }
    const timer = this.schedule(() => {
      if (this.phase.kind === "degraded" && this.phase.timer === timer) this.phase.onLost();
    }, DISCONNECT_GRACE_MS);
    this.enter(Phase.degraded(this.phase, timer, onLost));
  }

  /** Starts rescue after the observed path is lost. */
  pathChanged(state, attempt, onFailure) {
    return this.observePath(state, () => this.rescue(attempt, onFailure));
  }

  /** Runs at most one rescue and confines cleanup to the phase that started it. */
  rescue(attempt, onFailure) {
    if (!this.inBand) return undefined;
    const phase = this.enter(Phase.rescuing());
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
  const remaining = () => timeLeft(expires, clock);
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
      const delayMs = expires - clock();
      if (delayMs > 0) await sleep(Math.min(RESCUE_BACKOFF_MS, delayMs));
    }
  }
  if (!current()) return;
  cleanup();
  throw new Error("RTC rescue window elapsed", { cause: lastCause });
}

/** Sends hang-up and lets the open data channel drain before the peer is closed. */
export async function deliverHangup(channel, fallback, { clock = now, sleep = delay } = {}) {
  const payload = { reason: BROWSER_DISCONNECTED };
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
