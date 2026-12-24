/** Microphone selection, audio constraints, level meter and output device. */

import { refreshDevices } from "./devices.js";
import { aecStateEl, audioPresetInput, audioSupportHint, autoGainControlInput, echoCancellationInput, micDeviceInput, micLevelFill, micLevelText, micStateEl, monoInput, noiseSuppressionInput, restrictOwnAudioInput, suppressLocalAudioPlaybackInput } from "./elements.js";
import { log, setStatus } from "./log.js";
import { session } from "./session.js";

let audioContext = null;
let micMeterTimer = null;
let micAnalyser = null;
let micMeterData = null;

function supportedAudioConstraints() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getSupportedConstraints) {
    return {};
  }
  return navigator.mediaDevices.getSupportedConstraints();
}

export function setExperimentalControlState() {
  const supported = supportedAudioConstraints();
  const items = [
    [restrictOwnAudioInput, "restrictOwnAudio"],
    [suppressLocalAudioPlaybackInput, "suppressLocalAudioPlayback"]
  ];
  for (const [input, key] of items) {
    const ok = Boolean(supported[key]);
    input.disabled = !ok;
    if (!ok) input.checked = false;
    input.parentElement.title = ok
      ? `${key} is exposed by this browser`
      : `${key} is not exposed by this browser`;
  }
  const support = [
    "echoCancellation",
    "noiseSuppression",
    "autoGainControl",
    "channelCount",
    "sampleRate",
    "latency",
    "restrictOwnAudio",
    "suppressLocalAudioPlayback"
  ].filter((key) => supported[key]);
  audioSupportHint.textContent = support.length
    ? `Supported audio constraints: ${support.join(", ")}`
    : "This browser did not report detailed audio constraint support.";
  log("audio.supported_constraints", supported);
}

export function applyPreset(value) {
  if (value === "raw") {
    echoCancellationInput.checked = false;
    noiseSuppressionInput.checked = false;
    autoGainControlInput.checked = false;
    monoInput.checked = false;
    restrictOwnAudioInput.checked = false;
    suppressLocalAudioPlaybackInput.checked = false;
  } else if (value === "strict-aec") {
    echoCancellationInput.checked = true;
    noiseSuppressionInput.checked = true;
    autoGainControlInput.checked = false;
    monoInput.checked = true;
    restrictOwnAudioInput.checked = !restrictOwnAudioInput.disabled;
    suppressLocalAudioPlaybackInput.checked = !suppressLocalAudioPlaybackInput.disabled;
  } else if (value === "voice-aec") {
    echoCancellationInput.checked = true;
    noiseSuppressionInput.checked = true;
    autoGainControlInput.checked = true;
    monoInput.checked = true;
    restrictOwnAudioInput.checked = false;
    suppressLocalAudioPlaybackInput.checked = false;
  }
}

export function markCustomPreset() {
  audioPresetInput.value = "custom";
}

function buildAudioConstraints() {
  const supported = supportedAudioConstraints();
  const audio = {};
  if (micDeviceInput.value) {
    audio.deviceId = { exact: micDeviceInput.value };
  }
  if (supported.echoCancellation || "echoCancellation" in supported) {
    audio.echoCancellation = echoCancellationInput.checked;
  }
  if (supported.noiseSuppression || "noiseSuppression" in supported) {
    audio.noiseSuppression = noiseSuppressionInput.checked;
  }
  if (supported.autoGainControl || "autoGainControl" in supported) {
    audio.autoGainControl = autoGainControlInput.checked;
  }
  if (monoInput.checked && supported.channelCount) {
    audio.channelCount = { ideal: 1 };
  }
  if (supported.sampleRate) {
    audio.sampleRate = { ideal: 48000 };
  }
  if (supported.latency) {
    audio.latency = { ideal: 0.02 };
  }
  if (restrictOwnAudioInput.checked && supported.restrictOwnAudio) {
    audio.restrictOwnAudio = true;
  }
  if (suppressLocalAudioPlaybackInput.checked && supported.suppressLocalAudioPlayback) {
    audio.suppressLocalAudioPlayback = true;
  }
  return audio;
}

function summarizeMicSettings(track) {
  const settings = track && track.getSettings ? track.getSettings() : {};
  return {
    deviceId: settings.deviceId,
    echoCancellation: settings.echoCancellation,
    noiseSuppression: settings.noiseSuppression,
    autoGainControl: settings.autoGainControl,
    restrictOwnAudio: settings.restrictOwnAudio,
    suppressLocalAudioPlayback: settings.suppressLocalAudioPlayback,
    sampleRate: settings.sampleRate,
    channelCount: settings.channelCount,
    latency: settings.latency
  };
}

export function updateMicStatus(track) {
  const settings = summarizeMicSettings(track);
  const capabilities = track && track.getCapabilities ? track.getCapabilities() : {};
  const aec = settings.echoCancellation === undefined
    ? "unknown"
    : settings.echoCancellation
      ? "on"
      : "off";
  setStatus(aecStateEl, aec);
  const rate = settings.sampleRate ? `${settings.sampleRate}Hz` : "active";
  const channels = settings.channelCount ? `${settings.channelCount}ch` : "";
  setStatus(micStateEl, `${rate}${channels ? ` ${channels}` : ""}`);
  log("mic.settings", settings);
  log("mic.capabilities", capabilities);
}

export async function openMicStream() {
  const constraints = { audio: buildAudioConstraints() };
  log("mic.constraints", constraints);
  try {
    return await navigator.mediaDevices.getUserMedia(constraints);
  } catch (error) {
    log("mic.constraints_failed", {
      message: error.message,
      name: error.name,
      fallback: true
    });
    const fallbackAudio = {
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
      channelCount: { ideal: 1 }
    };
    if (micDeviceInput.value) {
      fallbackAudio.deviceId = { exact: micDeviceInput.value };
    }
    const fallback = { audio: fallbackAudio };
    log("mic.constraints", fallback);
    return navigator.mediaDevices.getUserMedia(fallback);
  }
}

export function stopMicMeter() {
  if (micMeterTimer) clearInterval(micMeterTimer);
  micMeterTimer = null;
  micAnalyser = null;
  micMeterData = null;
  if (audioContext) {
    audioContext.close().catch(() => {});
  }
  audioContext = null;
  micLevelFill.style.width = "0%";
  micLevelText.textContent = "Mic level idle";
}

export function startMicMeter(stream) {
  stopMicMeter();
  if (!stream || !window.AudioContext && !window.webkitAudioContext) return;
  const AudioContextCtor = window.AudioContext || window.webkitAudioContext;
  audioContext = new AudioContextCtor();
  const source = audioContext.createMediaStreamSource(stream);
  micAnalyser = audioContext.createAnalyser();
  micAnalyser.fftSize = 1024;
  micMeterData = new Float32Array(micAnalyser.fftSize);
  source.connect(micAnalyser);
  micMeterTimer = setInterval(() => {
    if (!micAnalyser || !micMeterData) return;
    micAnalyser.getFloatTimeDomainData(micMeterData);
    let sum = 0;
    for (const sample of micMeterData) sum += sample * sample;
    const rms = Math.sqrt(sum / micMeterData.length);
    const db = rms > 0 ? 20 * Math.log10(rms) : -100;
    const pct = Math.max(0, Math.min(100, (db + 70) * 2.2));
    micLevelFill.style.width = `${pct}%`;
    micLevelText.textContent = `Mic level ${db.toFixed(1)} dBFS`;
  }, 100);
}

export async function replaceMicStream() {
  if (!session.pc) return;
  const nextStream = await openMicStream();
  const nextTrack = nextStream.getAudioTracks()[0];
  if (!nextTrack) {
    nextStream.getTracks().forEach((track) => track.stop());
    throw new Error("No audio track returned from getUserMedia");
  }
  const sender = session.pc.getSenders().find((item) => item.track && item.track.kind === "audio");
  if (sender) {
    await sender.replaceTrack(nextTrack);
  } else {
    session.pc.addTrack(nextTrack, nextStream);
  }
  if (session.micStream) session.micStream.getTracks().forEach((track) => track.stop());
  session.micStream = nextStream;
  updateMicStatus(nextTrack);
  startMicMeter(session.micStream);
  await refreshDevices();
}
