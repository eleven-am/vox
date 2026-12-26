/** Assistant audio element playback and ducking. */

import { assistantAudio, outputDeviceInput, playbackStateEl } from "./elements.js";
import { log, setStatus } from "./log.js";
import { session } from "./session.js";

let assistantBaseVolume = assistantAudio.volume;
let duckRestoreTimer = null;

let assistantSpeaking = false;

/** Whether the assistant currently has a live audio response. */
export function isAssistantSpeaking() { return assistantSpeaking; }

/** Tracks the audio response independently of the call transport. */
export function setAssistantSpeaking(speaking) { assistantSpeaking = speaking; }

export async function applyOutputDevice() {
  if (typeof assistantAudio.setSinkId !== "function") {
    log("speaker.output", { supported: false });
    return;
  }
  await assistantAudio.setSinkId(outputDeviceInput.value || "");
  log("speaker.output", {
    supported: true,
    sinkId: outputDeviceInput.value || "default"
  });
}

export async function attachAssistantAudio() {
  if (!session.remoteStream) return;
  if (assistantAudio.srcObject !== session.remoteStream) {
    assistantAudio.srcObject = session.remoteStream;
  }
  assistantAudio.muted = false;
  await applyOutputDevice().catch((error) => log("speaker.output_error", { message: error.message }));
  await assistantAudio.play().catch(() => {});
}

export function clearAssistantAudio() {
  assistantAudio.muted = true;
  setAssistantSpeaking(false);
  restoreAssistantAudio();
  setStatus(playbackStateEl, "cleared");
}

export function duckAssistantAudio(reason) {
  if (duckRestoreTimer) clearTimeout(duckRestoreTimer);
  if (!assistantAudio.dataset.ducked) {
    assistantBaseVolume = assistantAudio.volume;
  }
  assistantAudio.dataset.ducked = "true";
  assistantAudio.volume = Math.min(assistantBaseVolume, 0.2);
  log("assistant_audio.duck", { reason, volume: assistantAudio.volume });
}

export function restoreAssistantAudio() {
  if (duckRestoreTimer) clearTimeout(duckRestoreTimer);
  duckRestoreTimer = null;
  if (!assistantAudio.dataset.ducked) return;
  assistantAudio.volume = assistantBaseVolume;
  delete assistantAudio.dataset.ducked;
  log("assistant_audio.restore", { volume: assistantAudio.volume });
}

export function scheduleAssistantAudioRestore(delayMs = 500) {
  if (duckRestoreTimer) clearTimeout(duckRestoreTimer);
  duckRestoreTimer = setTimeout(() => restoreAssistantAudio(), delayMs);
}
