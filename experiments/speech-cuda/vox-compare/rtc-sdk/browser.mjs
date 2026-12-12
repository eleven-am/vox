import { createServer } from "node:http";
import { readFile, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { resolve } from "node:path";
import { chromium } from "playwright";
const { createVoxRtcGateway } = createRequire(import.meta.url)("@eleven-am/vox-rtc-server");

const upstream = process.argv[2];
const offerPath = process.argv[3];
if (!upstream || !offerPath) throw new Error("Vox URL and local offer path are required");
const sdkRoot = resolve("node_modules/@eleven-am/vox-rtc-client/dist");
const server = createServer(async (request, response) => {
    if (request.url === "/") {
        response.writeHead(200, { "content-type": "text/html" }).end("<!doctype html><title>Vox RTC diagnostic</title>");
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
        session.configure({
            sttModel: "parakeet-stt:tdt-0.6b-v3",
            ttsModel: "kokoro-tts:v1.0",
            voice: "af_heart",
            turnProfile: "browser_default",
        });
    },
});
const detach = gateway.attach(server);
await new Promise((ok, reject) => server.once("error", reject).listen(0, "127.0.0.1", ok));
let browser;
try {
    browser = await chromium.launch({ args: ["--autoplay-policy=no-user-gesture-required"] });
    const page = await browser.newPage();
    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    const result = await page.evaluate(async () => {
        const { VoxRtcBrowserClient } = await import("/sdk/index.js");
        const events = [];
        let peer;
        let offer;
        const audio = new AudioContext();
        await audio.resume();
        const synthetic = audio.createMediaStreamDestination();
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
                events.push({ type, code: data?.code, message: data?.message });
            }
        });
        client.on("remoteTrack", event => events.push({ type: "remote_track", kind: event.track.kind }));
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
        } catch (error) {
            failure = error.message;
        } finally {
            await client.disconnect();
            await audio.close();
        }
        return { offer, connected, failure, events };
    });
    const { offer, ...report } = result;
    if (offer) await writeFile(offerPath, JSON.stringify(offer), { mode: 0o600 });
    console.log(JSON.stringify({ test: "browser_sdk", ...report, offer_captured: !!offer }));
    if (report.failure || !report.connected ||
        !["remote_track", "data_channel_open"].every(type => report.events.some(event => event.type === type))) {
        process.exitCode = 1;
    }
} finally {
    await browser?.close();
    detach();
    await gateway.close();
    server.close();
}
