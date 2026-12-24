/** Backend wire event handling. */

import { falsePositiveCountEl, interruptCountEl, playbackStateEl, turnPreviewsInput, turnStateEl } from "./elements.js";
import { appendDataEvent, log, setStatus, timeline } from "./log.js";
import { attachAssistantAudio, clearAssistantAudio, duckAssistantAudio, restoreAssistantAudio, scheduleAssistantAudioRestore } from "./playout.js";
import { session } from "./session.js";

let interruptions = 0;
let falsePositives = 0;

export function handleWireEvent(event) {
  const type = event.type || "message";
  timeline(type, event);
  if (type === "client.event" || type === "browser.event") {
    appendDataEvent("backend<-browser", {
      event: event.event,
      payload: Object.prototype.hasOwnProperty.call(event, "payload") ? event.payload : null
    });
  }
  if (type === "session.created") {
    setStatus(turnStateEl, "listening");
    if (turnPreviewsInput.checked && !event.session?.turn_previews) {
      log("preview.unavailable", { detector: event.session?.turn_detector });
    }
  }
  if (type === "response.created") {
    setStatus(playbackStateEl, "starting");
    attachAssistantAudio();
  }
  if (type === "response.done") {
    session.assistantSpeaking = false;
    restoreAssistantAudio();
    setStatus(playbackStateEl, "done");
  }
  if (type === "response.cancelled") {
    session.assistantSpeaking = false;
    restoreAssistantAudio();
    setStatus(playbackStateEl, "cancelled");
  }
  if (type === "response.audio.clear") clearAssistantAudio();
  if (type === "input_audio_buffer.speech_started" && session.assistantSpeaking) {
    duckAssistantAudio("server_speech_started");
  }
  if (type === "interruption.detected") {
    interruptions += 1;
    setStatus(interruptCountEl, String(interruptions));
  }
  if (type === "interruption.false_positive") {
    falsePositives += 1;
    setStatus(falsePositiveCountEl, String(falsePositives));
    scheduleAssistantAudioRestore();
    attachAssistantAudio();
  }
  if (type === "turn.state_changed") {
    setStatus(turnStateEl, event.state);
    if (event.state === "speaking") {
      session.assistantSpeaking = true;
      restoreAssistantAudio();
    } else if (["idle", "listening", "thinking", "interrupted"].includes(event.state)) {
      session.assistantSpeaking = false;
      if (event.state !== "interrupted") restoreAssistantAudio();
    }
  }
}
