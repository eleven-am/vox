/** The backend event data channel. */

import { dataChannelStateEl, sendDataEventBtn } from "./elements.js";
import { appendDataEvent, log, setStatus, timeline } from "./log.js";
import { receiveDataControl } from "./signalling.js";
import { controlChannel, session } from "./session.js";
import { startRtcStats, stopRtcStats } from "./stats.js";

/** Sends an application event when the data channel is open. */
export function sendDataChannelEvent(event, payload = {}) {
  const channel = controlChannel();
  if (channel?.readyState !== "open") return false;
  const envelope = { event, payload };
  channel.send(JSON.stringify(envelope));
  appendDataEvent("browser->backend", envelope);
  return true;
}

/** Attaches diagnostics and control handlers to the current data channel. */
export function bindDataChannel(channel, onLoss) {
  session.dataChannel = channel;
  setStatus(dataChannelStateEl, channel.readyState || "connecting");
  log("datachannel.bound", { label: channel.label, readyState: channel.readyState });
  timeline("datachannel.bound", { state: channel.readyState || "connecting" });
  sendDataEventBtn.disabled = controlChannel()?.readyState !== "open";
  channel.onopen = () => {
    if (session.dataChannel !== channel) return;
    setStatus(dataChannelStateEl, "open");
    sendDataEventBtn.disabled = controlChannel()?.readyState !== "open";
    log("datachannel.open", { label: channel.label });
    timeline("datachannel.open", { state: "open" });
    startRtcStats();
  };
  channel.onclose = () => {
    if (session.dataChannel !== channel) {
      if (controlChannel() === channel) onLoss();
      return;
    }
    setStatus(dataChannelStateEl, "closed");
    sendDataEventBtn.disabled = controlChannel()?.readyState !== "open";
    stopRtcStats();
    log("datachannel.close", { label: channel.label });
    timeline("datachannel.close", { state: "closed" });
    session.dataChannel = null;
    onLoss();
  };
  channel.onerror = () => {
    if (session.dataChannel !== channel && controlChannel() !== channel) return;
    log("datachannel.error", { label: channel.label });
    timeline("datachannel.error", { state: "error" });
    onLoss();
  };
  channel.onmessage = (event) => {
    if (session.dataChannel !== channel && controlChannel() !== channel) return;
    let payload = event.data;
    if (typeof event.data === "string") {
      try {
        payload = JSON.parse(event.data);
      } catch {
        payload = { raw: event.data };
      }
    }
    if (payload?.control === true && typeof payload.event === "string") {
      receiveDataControl(payload, channel);
      return;
    }
    log("datachannel.message", payload);
    timeline("datachannel.message", {});
    appendDataEvent("browser<-backend", payload);
  };
}
