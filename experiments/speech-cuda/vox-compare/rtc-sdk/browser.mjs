import { createServer } from "node:http";
import { readFile, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { resolve } from "node:path";
import { chromium } from "playwright";
import { VOICE, voicedFixture, voicedPass, VoicedTurn } from "./voiced.mjs";
const { createVoxRtcGateway } = createRequire(import.meta.url)("@eleven-am/vox-rtc-server");

const upstream = process.argv[2];
const offerPath = process.argv[3];
if (!upstream || !offerPath) throw new Error("Vox URL and local offer path are required");
const [wav, reference, ...extra] = process.argv.slice(4);
if (!!wav !== !!reference || extra.length) throw new Error("Supply both a public WAV and its reference transcript");
const fixture = wav ? await voicedFixture(wav, reference) : null;
const turn = fixture ? new VoicedTurn(fixture.expected) : null;
const sdkRoot = resolve("node_modules/@eleven-am/vox-rtc-client/dist");
const server = createServer(async (request, response) => {
    if (request.url === "/") {
        response.writeHead(200, { "content-type": "text/html" }).end("<!doctype html><title>Vox RTC diagnostic</title>");
        return;
    }
    if (fixture && request.url === "/fixture.wav") {
        response.writeHead(200, {
            "content-type": "audio/wav", "content-length": fixture.audio.length, "cache-control": "no-store",
        }).end(fixture.audio);
        return;
    }
    if (turn && request.url === "/turn-status") {
        response.writeHead(200, {
            "content-type": "application/json", "cache-control": "no-store",
        }).end(JSON.stringify(turn.observation()));
        return;
    }
    const file = /^\/sdk\/([a-z-]+\.js)$/.exec(request.url)?.[1];
    if (!file) return response.writeHead(404).end();
    try {
        const content = await readFile(resolve(sdkRoot, file));
        response.writeHead(200, { "content-type": "text/javascript" }).end(content);
    } catch {
        response.writeHead(404).end();
    }
});
const gateway = createVoxRtcGateway({
    path: "/rtc",
    voxHttpBase: upstream,
    apiKey: process.env.VOX_API_KEY,
    onSessionCreated({ session }) {
        turn?.attach(session);
        session.configure({
            sttModel: "parakeet-stt:tdt-0.6b-v3",
            ttsModel: VOICE.model,
            voice: VOICE.voice,
            turnProfile: "browser_default",
            ...(turn ? { speechContext: true } : {}),
        });
    },
    onSessionClosed() {
        turn?.close();
    },
});
const detach = gateway.attach(server);
await new Promise((ok, reject) => server.once("error", reject).listen(0, "127.0.0.1", ok));
let browser;
try {
    browser = await chromium.launch({ args: ["--autoplay-policy=no-user-gesture-required"] });
    const page = await browser.newPage();
    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    const result = await page.evaluate(async voiced => {
        const { VoxRtcBrowserClient } = await import("/sdk/index.js");
        const events = [];
        let peer;
        let offer;
        const audio = new AudioContext();
        await audio.resume();
        const synthetic = audio.createMediaStreamDestination();
        let lastWordToAudioMs = null;
        let monitor = null;
        const client = new VoxRtcBrowserClient({
            signalingEndpoint: "/rtc",
            signalingTimeoutMs: 12000,
            peerConnectionFactory(config) {
                peer = new RTCPeerConnection(config);
                const setLocalDescription = peer.setLocalDescription.bind(peer);
                peer.setLocalDescription = async description => {
                    await setLocalDescription(description);
                    const local = peer.localDescription;
                    if (local?.type === "offer") offer = { type: local.type, sdp: local.sdp };
                };
                return peer;
            },
            getUserMedia: async () => synthetic.stream,
        });
        client.on("signalingMessage", ({ type, data }) => {
            if (["session.created", "rtc.answer", "rtc.signaling_error", "rtc.session.closed"].includes(type)) {
                events.push({ type, code: data?.code, ...(!voiced ? { message: data?.message } : {}) });
            }
        });
        client.on("remoteTrack", event => events.push({ type: "remote_track", kind: event.track.kind }));
        if (voiced) client.on("remoteTrack", ({ track, streams }) => {
            if (monitor || track.kind !== "audio") return;
            const stream = streams[0] ?? new MediaStream([track]);
            const remoteAudio = audio.createMediaStreamSource(stream);
            monitor = audio.createAnalyser();
            monitor.fftSize = 1024;
            const muted = audio.createGain();
            muted.gain.value = 0;
            remoteAudio.connect(monitor).connect(muted).connect(audio.destination);
        });
        let notifyDataOpen;
        const dataOpen = new Promise(resolve => { notifyDataOpen = resolve; });
        client.on("dataChannelOpen", () => {
            events.push({ type: "data_channel_open" });
            notifyDataOpen();
        });
        let failure = null;
        let connected = false;
        try {
            await client.connect();
            connected = peer.connectionState === "connected";
            let timer;
            try {
                await Promise.race([
                    dataOpen,
                    new Promise((_, reject) => {
                        timer = setTimeout(() => reject(new Error("Browser SDK data channel did not open")), 3000);
                    }),
                ]);
            } finally {
                clearTimeout(timer);
            }
            if (voiced) {
                const fixture = await fetch("/fixture.wav", { signal: AbortSignal.timeout(3000) });
                if (!fixture.ok) throw new Error("voiced_fixture_unavailable");
                const clip = await audio.decodeAudioData(await fixture.arrayBuffer());
                if (clip.duration <= 0 || clip.duration > 15) throw new Error("voiced_fixture_duration");
                const source = audio.createBufferSource();
                source.buffer = clip;
                source.connect(synthetic);
                const start = audio.currentTime + 0.2;
                const clipEnd = start + clip.duration;
                source.start(start);
                const samples = new Float32Array(1024);
                const deadline = performance.now() + (clip.duration + 20) * 1000;
                let replyDoneAt = null;
                let nextStatus = 0;
                while (performance.now() < deadline) {
                    if (lastWordToAudioMs === null && monitor) {
                        monitor.getFloatTimeDomainData(samples);
                        if (samples.some(sample => Math.abs(sample) > 0.01)) {
                            lastWordToAudioMs = Math.round((audio.currentTime - clipEnd) * 1000);
                        }
                    }
                    if (lastWordToAudioMs !== null && lastWordToAudioMs < 0) {
                        throw new Error("remote_audio_before_fixture_end");
                    }
                    if (performance.now() >= nextStatus) {
                        const response = await fetch("/turn-status", { signal: AbortSignal.timeout(1000) });
                        if (!response.ok) throw new Error("voiced_status_unavailable");
                        const report = await response.json();
                        if (report.failure) throw new Error("voiced_turn_failed");
                        if (report.done) replyDoneAt ??= performance.now();
                        nextStatus = performance.now() + 100;
                    }
                    if (lastWordToAudioMs !== null && replyDoneAt !== null &&
                        performance.now() >= replyDoneAt + 700) break;
                    await new Promise(resolve => setTimeout(resolve, 10));
                }
                if (lastWordToAudioMs === null) throw new Error("no_remote_audio");
                if (replyDoneAt === null) throw new Error("no_reply_done");
            }
        } catch (error) {
            const known = ["voiced_fixture_unavailable", "voiced_fixture_duration", "voiced_turn_failed",
                "remote_audio_before_fixture_end", "no_remote_audio", "no_reply_done", "voiced_status_unavailable"];
            failure = !voiced || known.includes(error.message) ? error.message : "voiced_browser_failed";
        } finally {
            await client.disconnect();
            await audio.close();
        }
        return { offer, connected, failure, events, ...(voiced ? { lastWordToAudioMs } : {}) };
    }, !!fixture);
    if (turn) {
        const deadline = Date.now() + 3000;
        while (!turn.closed && Date.now() < deadline) {
            await new Promise(resolve => setTimeout(resolve, 20));
        }
    }
    const { offer, ...report } = result;
    if (offer) await writeFile(offerPath, JSON.stringify(offer), { mode: 0o600 });
    const voicedReport = turn?.observation();
    console.log(JSON.stringify({
        test: turn ? "browser_sdk_voiced" : "browser_sdk", ...report, offer_captured: !!offer,
        ...(turn ? { turn: voicedReport, audio_sha256: fixture.audioSha256,
            reference_sha256: fixture.referenceSha256 } : {}),
    }));
    if (report.failure || !report.connected ||
        (turn && !voicedPass(voicedReport, report)) ||
        !["remote_track", "data_channel_open"].every(type => report.events.some(event => event.type === type))) {
        process.exitCode = 1;
    }
} finally {
    await browser?.close();
    detach();
    await gateway.close();
    server.close();
}
