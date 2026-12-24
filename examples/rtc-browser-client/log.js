/** Event log, status and timeline output. */

import { dataEventLogEl, logEl, timelineEl } from "./elements.js";

export function log(type, payload) {
  const line = `[${new Date().toISOString()}] ${type} ${JSON.stringify(payload)}`;
  logEl.textContent += `${line}\n`;
  logEl.scrollTop = logEl.scrollHeight;
}

export function setStatus(el, value) {
  el.textContent = value || "idle";
}

export function appendDataEvent(direction, payload) {
  const line = `[${new Date().toISOString()}] ${direction} ${JSON.stringify(payload)}`;
  dataEventLogEl.textContent += `${line}\n`;
  dataEventLogEl.scrollTop = dataEventLogEl.scrollHeight;
}

export function timeline(type, payload = {}) {
  const row = document.createElement("div");
  const important = [
    "interruption.detected",
    "response.audio.clear",
    "response.cancelled",
    "turn.state_changed"
  ];
  if (type === "interruption.false_positive") row.className = "warn";
  if (important.includes(type)) row.className = "danger";
  const at = document.createElement("span");
  at.textContent = new Date().toLocaleTimeString();
  const text = document.createElement("strong");
  const suffix = payload.state
    ? ` ${payload.state}`
    : payload.candidateType
      ? ` ${payload.candidateType}`
      : payload.response_id
        ? ` ${payload.response_id}`
        : "";
  text.textContent = `${type}${suffix}`;
  row.append(at, text);
  timelineEl.prepend(row);
  while (timelineEl.children.length > 80) timelineEl.lastChild.remove();
}
