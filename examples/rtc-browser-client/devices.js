/** Microphone and output device lists. */

import { assistantAudio, micDeviceInput, outputDeviceInput } from "./elements.js";
import { log } from "./log.js";

function setSelectOptions(select, devices, fallbackLabel) {
  const previous = select.value;
  select.replaceChildren();
  const fallback = document.createElement("option");
  fallback.value = "";
  fallback.textContent = fallbackLabel;
  select.append(fallback);
  for (const device of devices) {
    const option = document.createElement("option");
    option.value = device.deviceId;
    option.textContent = device.label || `${fallbackLabel} ${select.options.length}`;
    select.append(option);
  }
  if ([...select.options].some((option) => option.value === previous)) {
    select.value = previous;
  }
}

export async function refreshDevices() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
    log("devices.error", { message: "mediaDevices.enumerateDevices is unavailable" });
    return;
  }
  const devices = await navigator.mediaDevices.enumerateDevices();
  setSelectOptions(
    micDeviceInput,
    devices.filter((device) => device.kind === "audioinput"),
    "Default microphone"
  );
  setSelectOptions(
    outputDeviceInput,
    devices.filter((device) => device.kind === "audiooutput"),
    "System default"
  );
  outputDeviceInput.disabled = typeof assistantAudio.setSinkId !== "function";
  log("devices", {
    audioinput: devices.filter((device) => device.kind === "audioinput").length,
    audiooutput: devices.filter((device) => device.kind === "audiooutput").length,
    setSinkId: typeof assistantAudio.setSinkId === "function"
  });
}
