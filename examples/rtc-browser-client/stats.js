/** WebRTC inbound audio statistics collection. */

import { sendDataChannelEvent } from "./datachannel.js";
import { log } from "./log.js";
import { session } from "./session.js";

let rtcStatsTimer = null;
let previousInboundAudio = new Map();

/**
 * The average jitter-buffer delay and samples emitted per second of an
 * inbound audio stat since its previous sample, or nulls on the first one.
 */
function inboundPlayoutRate(stat) {
  const previous = previousInboundAudio.get(stat.id);
  previousInboundAudio.set(stat.id, stat);
  const rate = { averageJitterBufferDelaySeconds: null, emittedSamplesPerSecond: null };
  if (!previous) return rate;
  const emitted = stat.jitterBufferEmittedCount - previous.jitterBufferEmittedCount;
  const seconds = (stat.timestamp - previous.timestamp) / 1000;
  if (emitted < 0) return rate;
  if (emitted > 0) rate.averageJitterBufferDelaySeconds = (stat.jitterBufferDelay - previous.jitterBufferDelay) / emitted;
  if (seconds > 0) rate.emittedSamplesPerSecond = Math.round(emitted / seconds);
  return rate;
}

async function collectRtcStats() {
  if (!session.pc) return null;
  const report = await session.pc.getStats();
  const payload = {
    timestamp: new Date().toISOString(),
    connectionState: session.pc.connectionState,
    iceConnectionState: session.pc.iceConnectionState,
    selectedCandidatePair: null,
    inboundAudio: [],
    outboundAudio: []
  };
  const statsById = new Map();
  report.forEach((stat) => statsById.set(stat.id, stat));
  report.forEach((stat) => {
    if (stat.type === "candidate-pair" && stat.selected) {
      const local = statsById.get(stat.localCandidateId);
      const remote = statsById.get(stat.remoteCandidateId);
      payload.selectedCandidatePair = {
        currentRoundTripTime: stat.currentRoundTripTime,
        availableOutgoingBitrate: stat.availableOutgoingBitrate,
        nominated: stat.nominated,
        state: stat.state,
        localCandidateType: local && local.candidateType,
        remoteCandidateType: remote && remote.candidateType,
        protocol: local && local.protocol
      };
    } else if (stat.type === "inbound-rtp" && stat.kind === "audio") {
      const playout = inboundPlayoutRate(stat);
      payload.inboundAudio.push({
        averageJitterBufferDelaySeconds: playout.averageJitterBufferDelaySeconds,
        emittedSamplesPerSecond: playout.emittedSamplesPerSecond,
        packetsReceived: stat.packetsReceived,
        packetsLost: stat.packetsLost,
        jitter: stat.jitter,
        bytesReceived: stat.bytesReceived,
        concealedSamples: stat.concealedSamples,
        concealmentEvents: stat.concealmentEvents,
        jitterBufferDelay: stat.jitterBufferDelay,
        jitterBufferEmittedCount: stat.jitterBufferEmittedCount,
        audioLevel: stat.audioLevel
      });
    } else if (stat.type === "outbound-rtp" && stat.kind === "audio") {
      payload.outboundAudio.push({
        packetsSent: stat.packetsSent,
        bytesSent: stat.bytesSent,
        retransmittedPacketsSent: stat.retransmittedPacketsSent,
        targetBitrate: stat.targetBitrate
      });
    }
  });
  return payload;
}

export function startRtcStats() {
  stopRtcStats();
  rtcStatsTimer = setInterval(async () => {
    try {
      const stats = await collectRtcStats();
      if (!stats) return;
      sendDataChannelEvent("rtc.stats", stats);
      log("rtc.stats", stats);
    } catch (error) {
      log("rtc.stats_error", { message: error.message });
    }
  }, 1000);
}

export function stopRtcStats() {
  if (rtcStatsTimer) clearInterval(rtcStatsTimer);
  rtcStatsTimer = null;
  previousInboundAudio.clear();
}
