import { VoxRtcBrowserClient } from "/sdk/index.js";

const audio = document.querySelector("#audio");
const previews = document.querySelector("#previews");
const startButton = document.querySelector("#connect");
const stopButton = document.querySelector("#disconnect");
const playSample = document.querySelector("#play-sample");
const status = document.querySelector("#status");
const timeline = document.querySelector("#timeline");
const finalType = "conversation.item.input_audio_transcription.completed";
let active;

function log(kind, fields = {}) {
    const row = { kind, at: performance.now(), ...fields };
    timeline.textContent += `${kind} ${JSON.stringify(fields)}\n`;
    return row;
}

async function connect({ enabled, fixture = null, barge = false, chatterbox = false, compare = false, sampleOnly = false }) {
    if (active) throw new Error("Disconnect the existing call");
    const context = new AudioContext();
    const call = {
        context, enabled, fixture, barge, events: [], first: null, connected: false,
        lastWord: null, final: null, speechStopped: null, overlap: null, audioByResponse: new Map(),
        record(kind, fields) { this.events.push(log(kind, fields)); },
    };
    active = call;
    startButton.disabled = true;
    stopButton.disabled = false;
    previews.disabled = true;
    try {
        await context.resume();
        if (fixture !== null) await prepareFixture(call);
        else audio.muted = false;
        call.client = new VoxRtcBrowserClient({
            signalingEndpoint: compare ? "/rtc/compare" : barge && chatterbox ? "/rtc/barge-chatterbox" : barge ? "/rtc/barge" : enabled ? "/rtc/on" : "/rtc/off",
            audioElement: audio,
            autoPlayRemoteAudio: true,
            audioDucking: true,
            audioConstraints: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
            peerConnectionFactory(config) {
                call.peer = new RTCPeerConnection(config);
                return call.peer;
            },
            ...(fixture !== null ? { getUserMedia: async () => call.destination.stream } : {}),
        });
        call.client.on("state", state => {
            status.textContent = `${state.status} · ${state.peerConnectionState}`;
            if (state.status === "closed") call.record("closed", {});
        });
        call.client.on("sessionError", error => call.record("session_error", {
            code: error.code, message: error.message, recoverable: error.recoverable,
        }));
        call.client.on("error", error => call.record("error", { message: error.message }));
        call.client.on("dataChannelOpen", () => { playSample.disabled = false; });
        call.client.on("dataChannelClose", () => { playSample.disabled = true; });
        call.client.on("remoteTrack", event => call.record("remote_track", {
            mediaKind: event.track.kind, streams: event.streams.length,
        }));
        call.client.on("signalingMessage", event => signal(call, event));
        call.client.onClientEvent(({ event, payload }) => {
            if (event === "test.metric") call.record("metric", payload);
        });
        if (fixture !== null) {
            call.client.on("remoteStream", stream => attachOutputMeter(call, stream));
        }
        await call.client.connect();
        call.connected = true;
        call.record("sdk_connected", {});
        if (fixture !== null && !sampleOnly) playFixture(call);
    } catch (error) {
        call.record("failed", { message: error.message });
        await disconnect();
        throw error;
    }
}

function signal(call, { type, data }) {
    if (type === "session.created") call.record(type, data.session);
    else if (type === "input_audio_buffer.speech_started") call.record("speech_started", { timestampMs: data.timestamp_ms });
    else if (type === "rtc.answer") {
        const media = data.answer?.sdp?.split(/\r?\n/).filter(line => /^(m=audio|a=send|a=recv|a=inactive|a=msid)/.test(line));
        call.record("answer_media", { media });
    }
    else if (type === "input_audio_buffer.speech_stopped") {
        call.speechStopped = performance.now();
        call.record("vad_stopped", { timestampMs: data.timestamp_ms });
    }
    else if (type === finalType) {
        call.final = call.final ?? { ...data, arrived: performance.now() };
        call.record("final", {
            transcript: data.transcript, previewId: data.preview_id,
            ...(call.speechStopped === null ? {} : { vadEventToFinalMs: Math.round(performance.now() - call.speechStopped) }),
        });
    } else if (type === "response.created") {
        call.record(type, { id: data.generation_id, output: data.output });
        call.meter?.port.postMessage({ id: data.generation_id });
    } else if (type === "response.spoken_text.resolved") {
        call.record(type, { id: data.generation_id, text: data.spoken_text, status: data.partial_status });
    } else if (["response.done", "response.cancelled", "response.audio.clear", "turn.preview", "turn.preview.revoked",
        "interruption.detected", "interruption.false_positive", "rtc.session.closed"].includes(type)) {
        call.record(type, { id: data.generation_id, previewId: data.preview_id, reason: data.reason });
    }
}

async function prepareFixture(call) {
    await call.context.audioWorklet.addModule("/meter.mjs");
    call.clip = await readFixture(call, call.fixture);
    if (call.barge) call.interruption = await readFixture(call, 4);
    call.destination = call.context.createMediaStreamDestination();
    const room = call.context.createBuffer(1, call.context.sampleRate, call.context.sampleRate);
    const samples = room.getChannelData(0);
    let seed = 41;
    for (let i = 0; i < samples.length; i++) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        samples[i] = (seed / 0xffffffff - 0.5) * 0.002;
    }
    const floor = call.context.createBufferSource();
    floor.buffer = room;
    floor.loop = true;
    floor.connect(call.destination);
    floor.start();
}

async function readFixture(call, fixture) {
    const response = await fetch(`/fixture/${fixture}.wav`);
    if (!response.ok) throw new Error("Test clip unavailable");
    return call.context.decodeAudioData(await response.arrayBuffer());
}

function attachOutputMeter(call, stream) {
    if (call.meter) return;
    const context = call.context;
    call.meter = new AudioWorkletNode(context, "first-reply-sample", { outputChannelCount: [1] });
    call.source = context.createMediaStreamSource(stream);
    call.source.connect(call.meter).connect(context.destination);
    audio.muted = true;
    audio.play().catch(error => call.record("audio_element_error", { message: error.message }));
    call.meter.port.onmessage = ({ data: { kind, id, time } }) => {
        const clock = context.getOutputTimestamp();
        const at = clock.performanceTime + 1000 * (time - clock.contextTime);
        const audio = call.audioByResponse.get(id) ?? {};
        audio[kind] = at;
        call.audioByResponse.set(id, audio);
        if (kind !== "first" || call.first !== null) return;
        call.first = at;
        call.record("scheduled_audio", { atMs: call.first });
        if (call.barge) {
            const begin = context.currentTime + 2.2;
            const onset = clock.performanceTime + 1000 * (begin - clock.contextTime);
            call.overlap = { id, onset, end: onset + 1000 * call.interruption.duration };
            playBuffer(call, call.interruption, begin);
        }
    };
}

function playFixture(call) {
    const context = call.context;
    const begin = context.currentTime + 0.3;
    call.lastWord = performance.now() + 1000 * (begin - context.currentTime + call.clip.duration);
    playBuffer(call, call.clip, begin);
}

function playBuffer(call, buffer, begin) {
    const source = call.context.createBufferSource();
    source.buffer = buffer;
    source.connect(call.destination);
    source.start(begin);
}

function snapshot() {
    const call = active;
    if (!call) return null;
    const lastWord = call.lastWord;
    return {
        events: call.events, connected: call.connected, final: call.final,
        cutoff: call.final !== null && call.final.arrived < lastWord,
        lastWordToFinalMs: call.final && Math.round(call.final.arrived - lastWord),
        lastWordToAudioMs: call.first === null ? null : Math.round(call.first - lastWord),
        overlap: call.overlap, audioByResponse: Object.fromEntries(call.audioByResponse),
    };
}

async function disconnect() {
    const call = active;
    active = null;
    try { await call?.client?.disconnect(); }
    finally {
        if (call) await call.context.close();
        startButton.disabled = false;
        stopButton.disabled = true;
        playSample.disabled = true;
        previews.disabled = false;
        status.textContent = "Idle";
    }
}

startButton.onclick = () => connect({ enabled: previews.checked }).catch(error => log("error", { message: error.message }));
stopButton.onclick = () => disconnect().catch(error => log("error", { message: error.message }));
playSample.onclick = () => {
    try {
        active?.record("sample_requested", {});
        active?.client.sendEvent({ event: "test.play_sample" });
    }
    catch (error) { log("error", { message: error.message }); }
};
window.voxAcceptance = { connect, snapshot, disconnect };
window.voxAcceptance.captureSample = () => {
    if (!active?.client.remoteStream) throw new Error("No browser audio track to capture");
    const recorder = new MediaRecorder(active.client.remoteStream, { mimeType: "audio/webm;codecs=opus" });
    const chunks = [];
    recorder.ondataavailable = ({ data }) => chunks.push(data);
    recorder.start();
    return () => new Promise(resolve => {
        recorder.onstop = async () => {
            const blob = new Blob(chunks, { type: recorder.mimeType });
            resolve(Array.from(new Uint8Array(await blob.arrayBuffer())));
        };
        recorder.stop();
    });
};
window.voxAcceptance.stats = async () => {
    if (!active?.peer) return null;
    const stats = await active.peer.getStats();
    return [...stats.values()].filter(stat =>
        ["candidate-pair", "inbound-rtp", "outbound-rtp", "media-source"].includes(stat.type)
    ).map(({ type, kind, state, nominated, bytesSent, bytesReceived, packetsSent, packetsReceived, audioLevel,
        totalSamplesDuration, totalAudioEnergy, totalSamplesSent, remoteCandidateId, localCandidateId,
        packetsLost, concealedSamples, concealmentEvents, insertedSamplesForDeceleration, removedSamplesForAcceleration }) =>
        ({ type, kind, state, nominated, bytesSent, bytesReceived, packetsSent, packetsReceived, audioLevel,
            totalSamplesDuration, totalAudioEnergy, totalSamplesSent, remoteCandidateId, localCandidateId,
            packetsLost, concealedSamples, concealmentEvents, insertedSamplesForDeceleration, removedSamplesForAcceleration }));
};
