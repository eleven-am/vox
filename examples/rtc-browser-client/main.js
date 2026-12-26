/** Wires the page controls and starts the client. */

import { connect, disconnect } from "./connection.js";
import { sendDataChannelEvent } from "./datachannel.js";
import { refreshDevices } from "./devices.js";
import { applyAudioBtn, assistantText, audioPresetInput, autoGainControlInput, cancelBtn, clientEventPayload, connectBtn, disconnectBtn, echoCancellationInput, monoInput, noiseSuppressionInput, outputDeviceInput, playbackStateEl, refreshDevicesBtn, restrictOwnAudioInput, sendControlEventBtn, sendDataEventBtn, sendTextBtn, suppressLocalAudioPlaybackInput, turnDetectorInput, turnPreviewsInput } from "./elements.js";
import { log, setStatus } from "./log.js";
import { applyPreset, markCustomPreset, replaceMicStream, setExperimentalControlState } from "./microphone.js";
import { applyOutputDevice, attachAssistantAudio, clearAssistantAudio } from "./playout.js";
import { session } from "./session.js";
import { hasControl, sendControlMessage } from "./signalling.js";

function parseClientEventEnvelope() {
  const parsed = JSON.parse(clientEventPayload.value);
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("Client event must be a JSON object");
  }
  if (typeof parsed.event !== "string" || !parsed.event.trim()) {
    throw new Error("Client event requires a non-empty string 'event'");
  }
  return {
    event: parsed.event.trim(),
    payload: Object.prototype.hasOwnProperty.call(parsed, "payload") ? parsed.payload : null
  };
}
connectBtn.addEventListener("click", () => connect().catch(async (error) => {
  log("error", { message: error.message });
  await disconnect().catch((cleanupError) => log("error", { message: cleanupError.message }));
  connectBtn.disabled = false;
}));
disconnectBtn.addEventListener("click", () => disconnect().catch((error) => log("error", { message: error.message })));
refreshDevicesBtn.addEventListener("click", () => refreshDevices().catch((error) => log("devices.error", { message: error.message })));
applyAudioBtn.addEventListener("click", () => replaceMicStream().catch((error) => log("mic.apply_error", { message: error.message })));
outputDeviceInput.addEventListener("change", () => applyOutputDevice().catch((error) => log("speaker.output_error", { message: error.message })));
audioPresetInput.addEventListener("change", () => applyPreset(audioPresetInput.value));
[
  echoCancellationInput,
  noiseSuppressionInput,
  autoGainControlInput,
  monoInput,
  restrictOwnAudioInput,
  suppressLocalAudioPlaybackInput
].forEach((input) => input.addEventListener("change", markCustomPreset));
turnDetectorInput.addEventListener("change", () => {
  const rust = turnDetectorInput.value === "smart-turn";
  turnPreviewsInput.disabled = !rust;
  turnPreviewsInput.checked = rust;
});
sendTextBtn.addEventListener("click", () => {
  if (!hasControl()) return;
  clearAssistantAudio();
  attachAssistantAudio();
  setStatus(playbackStateEl, "requested");
  sendControlMessage("response.cancel");
  sendControlMessage("response.start");
  sendControlMessage("response.delta", { delta: assistantText.value });
  sendControlMessage("response.commit");
});
cancelBtn.addEventListener("click", () => {
  if (hasControl()) {
    sendControlMessage("response.cancel");
  }
});
sendControlEventBtn.addEventListener("click", () => {
  if (!hasControl()) return;
  try {
    const envelope = parseClientEventEnvelope();
    sendControlMessage("client.event", {
      event: envelope.event,
      payload: envelope.payload
    });
    log("control.client_event.sent", envelope);
  } catch (error) {
    log("client_event.error", { message: error.message });
  }
});
sendDataEventBtn.addEventListener("click", () => {
  if (!session.dataChannel || session.dataChannel.readyState !== "open") return;
  try {
    const envelope = parseClientEventEnvelope();
    sendDataChannelEvent(envelope.event, envelope.payload);
    log("datachannel.sent", envelope);
  } catch (error) {
    log("client_event.error", { message: error.message });
  }
});
if (navigator.mediaDevices) {
  navigator.mediaDevices.addEventListener("devicechange", () => {
    refreshDevices().catch((error) => log("devices.error", { message: error.message }));
  });
}
setExperimentalControlState();
refreshDevices().catch((error) => log("devices.error", { message: error.message }));
