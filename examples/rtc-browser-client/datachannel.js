/** The backend event data channel. */

import { dataChannelStateEl, sendDataEventBtn } from "./elements.js";
import { appendDataEvent, log, setStatus, timeline } from "./log.js";
import { session } from "./session.js";
import { startRtcStats, stopRtcStats } from "./stats.js";

export function sendDataChannelEvent(event, payload = {}) {
  if (!session.dataChannel || session.dataChannel.readyState !== "open") return false;
  const envelope = { event, payload };
  session.dataChannel.send(JSON.stringify(envelope));
  appendDataEvent("browser->backend", envelope);
  return true;
}

export function bindDataChannel(channel) {
  session.dataChannel = channel;
  setStatus(dataChannelStateEl, channel.readyState || "connecting");
  log("datachannel.bound", { label: channel.label, readyState: channel.readyState });
  timeline("datachannel.bound", { state: channel.readyState || "connecting" });
  sendDataEventBtn.disabled = channel.readyState !== "open";
  channel.onopen = () => {
    setStatus(dataChannelStateEl, "open");
    sendDataEventBtn.disabled = false;
    log("datachannel.open", { label: channel.label });
    timeline("datachannel.open", { state: "open" });
    startRtcStats();
  };
  channel.onclose = () => {
    setStatus(dataChannelStateEl, "closed");
    sendDataEventBtn.disabled = true;
    stopRtcStats();
    log("datachannel.close", { label: channel.label });
    timeline("datachannel.close", { state: "closed" });
    if (session.dataChannel === channel) session.dataChannel = null;
  };
  channel.onerror = () => {
    log("datachannel.error", { label: channel.label });
    timeline("datachannel.error", { state: "error" });
  };
  channel.onmessage = (event) => {
    let payload = event.data;
    if (typeof event.data === "string") {
      try {
        payload = JSON.parse(event.data);
      } catch {
        payload = { raw: event.data };
      }
    }
    log("datachannel.message", payload);
    timeline("datachannel.message", {});
    appendDataEvent("browser<-backend", payload);
  };
}
