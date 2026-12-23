import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { bargeReply, referenceVoice, sentence } from "./comparison.mjs";

const directory = dirname(fileURLToPath(import.meta.url));
const scratch = resolve(required("VOX_BROWSER_DEPENDENCIES"));
const require = createRequire(join(scratch, "package.json"));
const { createVoxRtcGateway } = require("@eleven-am/vox-rtc-server");
const client = join(scratch, "node_modules/@eleven-am/vox-rtc-client/dist");
const port = Number(process.env.VOX_BROWSER_PORT ?? "5178");
const model = "osiris/foundation";
const preview = "turn.preview";
const revoke = "turn.preview.revoked";
const final = "conversation.item.input_audio_transcription.completed";
const speech = "input_audio_buffer.speech_started";
const system = "Give one brief, conversational sentence. Remember earlier turns when relevant.";
const gatewayUrl = "https://litellm.horus.maix.ovh/v1/chat/completions";
const llmKey = process.env.VOX_SPOKEN_HISTORY_ONLY === "1" ? null : required("OPENAI_API_KEY");

function testVoice(mode) {
    return mode === "compare" || mode === "barge-chatterbox"
        ? referenceVoice : { model: "kokoro-tts:v1.0", voice: "af_heart" };
}

function isBarge(mode) {
    return mode === "barge" || mode === "barge-chatterbox";
}

function required(name) {
    const value = process.env[name];
    if (!value) throw new Error(`${name} is required`);
    return value;
}

class Draft {
    constructor(id, messages) {
        this.id = id;
        this.messages = JSON.stringify(messages);
        this.started = performance.now();
        this.abort = new AbortController();
        this.result = draftReply(messages, this.abort.signal).then(
            text => ({ text, ready: performance.now() }),
            () => ({ text: null, ready: performance.now() }),
        );
    }

    cancel() {
        this.abort.abort();
    }

    matches(id, messages) {
        return id !== undefined && id === this.id && this.messages === JSON.stringify(messages);
    }
}

async function draftReply(messages, signal) {
    const response = await fetch(gatewayUrl, {
        method: "POST",
        headers: { authorization: `Bearer ${llmKey}`, "content-type": "application/json" },
        body: JSON.stringify({ model, messages, stream: true, max_tokens: 96, temperature: 0 }),
        signal: AbortSignal.any([signal, AbortSignal.timeout(15000)]),
    });
    if (!response.ok || !response.body) throw new Error("Agent is unavailable");
    const decoder = new TextDecoder();
    let remaining = "";
    let text = "";
    for await (const chunk of response.body) {
        remaining += decoder.decode(chunk, { stream: true });
        const lines = remaining.split("\n");
        remaining = lines.pop();
        for (const line of lines) {
            if (!line.startsWith("data:")) continue;
            const data = line.slice(5).trim();
            if (data === "[DONE]" && text.trim()) return text.trim();
            const event = JSON.parse(data);
            if (event.error) throw new Error("Agent stream failed");
            text += event.choices?.[0]?.delta?.content ?? "";
            if (Buffer.byteLength(text) > 4000) throw new Error("Agent reply exceeded its budget");
        }
    }
    throw new Error("Agent stream ended before completion");
}

class Call {
    constructor(session, enabled, mode) {
        this.session = session;
        this.enabled = enabled;
        this.mode = mode;
        this.history = [];
        this.cancelled = new Map();
        this.response = null;
        this.preview = null;
        this.pending = null;
        this.opening = false;
        this.closed = false;
        this.unsub = session.onEvent(event => this.event(event));
    }

    event({ type, data }) {
        if (type === "browser.event" && data.event === "test.play_sample" && !this.pending && !this.opening && !this.response) {
            this.sendReply(null, sentence).catch(() => this.metric("reply_failed"));
            return;
        }
        if (type === preview && this.enabled) {
            this.revoke();
            if (this.mode !== "compare" && !isBarge(this.mode) && !this.pending) {
                this.preview = new Draft(data.preview_id, this.messages(data.transcript));
            }
        } else if (type === revoke && this.preview?.id === data.preview_id) {
            this.revoke();
            this.metric("revoked");
        } else if (type === speech) {
            this.revoke();
        } else if (type === final) {
            this.commit(data).catch(() => this.metric("reply_failed"));
        } else if (type === "response.done" && this.response?.id === data.generation_id) {
            const { turn, text } = this.response;
            if (turn) turn.assistant = text;
            this.response = null;
        } else if (type === "response.cancelled" && this.response?.id === data.generation_id) {
            if (this.response.turn && this.history.includes(this.response.turn)) {
                this.cancelled.set(data.generation_id, this.response.turn);
            }
            this.response = null;
        } else if (type === "response.spoken_text.resolved") {
            const turn = this.cancelled.get(data.generation_id);
            this.cancelled.delete(data.generation_id);
            const retained = !!turn && this.history.includes(turn);
            if (retained) turn.assistant = data.spoken_text || null;
            this.metric("spoken_history", {
                id: data.generation_id, status: data.partial_status,
                saved: retained && !!turn.assistant,
            });
        }
    }

    messages(transcript) {
        const messages = [{ role: "system", content: system }];
        for (const turn of this.history) {
            messages.push({ role: "user", content: turn.user });
            if (turn.assistant) messages.push({ role: "assistant", content: turn.assistant });
        }
        messages.push({ role: "user", content: transcript });
        return messages;
    }

    revoke() {
        this.preview?.cancel();
        this.preview = null;
    }

    async commit(data) {
        if (this.mode === "compare") {
            await this.sendReply(null, sentence);
            return;
        }
        if (isBarge(this.mode)) {
            const text = this.history.length === 0
                ? bargeReply
                : "I heard your interruption clearly.";
            const turn = { user: data.transcript, assistant: null };
            this.history.push(turn);
            await this.sendReply(turn, text);
            return;
        }
        const committed = performance.now();
        const messages = this.messages(data.transcript);
        const reused = this.preview?.matches(data.preview_id, messages) ?? false;
        if (!reused) this.revoke();
        this.pending?.cancel();
        const draft = this.preview ?? new Draft(undefined, messages);
        const turn = { user: data.transcript, assistant: null };
        this.history.push(turn);
        this.history = this.history.slice(-8);
        this.preview = null;
        this.pending = draft;
        const output = await draft.result;
        if (this.pending !== draft) return;
        if (!output.text) {
            this.pending = null;
            return this.metric("reply_failed");
        }
        this.metric("draft", {
            enabled: this.enabled, reused,
            headStartMs: Math.max(0, Math.round(committed - draft.started)),
            finalToDraftReadyMs: Math.max(0, Math.round(output.ready - committed)),
        });
        await this.sendReply(turn, output.text, draft);
    }

    async sendReply(turn, text, draft = null) {
        if (this.opening || this.closed) return;
        this.opening = true;
        const wireOutputs = new Map();
        const unsubscribe = this.session.on("response.created", data =>
            wireOutputs.set(data.generation_id, data.output));
        let started;
        const voice = testVoice(this.mode);
        try {
            started = await this.session.startResponseAndWait({ timeoutMs: 3000, output: voice });
        } finally {
            unsubscribe();
            this.opening = false;
        }
        if (this.closed || (draft && this.pending !== draft)) {
            if (started.accepted) this.session.cancelResponse({ generationId: started.generationId });
            return;
        }
        this.pending = null;
        if (!started.accepted) return this.metric("reply_rejected", { code: started.error.code });
        const effective = wireOutputs.get(started.generationId);
        if (effective?.model !== voice.model || effective?.voice !== voice.voice) {
            this.session.cancelResponse({ generationId: started.generationId });
            return this.metric("unexpected_voice");
        }
        this.response = { id: started.generationId, turn, text };
        this.session.appendResponseText(text, { generationId: started.generationId });
        this.session.commitResponse({ generationId: started.generationId });
    }

    metric(kind, metric = {}) {
        this.session.sendClientEvent({ event: "test.metric", payload: { kind, ...metric } });
        console.log(JSON.stringify({ kind, previews: this.enabled, ...metric }));
    }

    close() {
        this.closed = true;
        this.revoke();
        this.pending?.cancel();
        this.pending = null;
        this.cancelled.clear();
        this.unsub();
    }
}

const calls = new Map();
const voxHttpBase = process.env.VOX_BROWSER_UPSTREAM ?? "http://127.0.0.1:51435";
const apiKey = required("VOX_API_KEY");
const server = createServer((request, response) => {
    serve(request, response).catch(() => response.writeHead(500).end("Harness error"));
});
const gateways = [];
const modes = llmKey === null ? ["barge", "barge-chatterbox", "compare"] : ["off", "on", "barge", "barge-chatterbox", "compare"];
for (const mode of modes) {
    const enabled = mode !== "off";
    const gateway = createVoxRtcGateway({
        path: `/rtc/${mode}`, voxHttpBase, apiKey,
        onSessionCreated({ session }) {
            const call = new Call(session, enabled, mode);
            calls.set(session, call);
            const voice = testVoice(mode);
            session.configure({
                sttModel: "parakeet-stt:tdt-0.6b-v3", ttsModel: voice.model, voice: voice.voice,
                turnProfile: "browser_default", turn_previews: enabled,
            });
        },
        onSessionClosed({ session }) {
            calls.get(session)?.close();
            calls.delete(session);
            console.log(JSON.stringify({ kind: "sdk_session_closed", previews: enabled }));
        },
    });
    gateways.push({ gateway, detach: gateway.attach(server) });
}

async function serve(request, response) {
    const path = new URL(request.url, "http://localhost").pathname;
    if (path === "/health") {
        response.writeHead(200).end("ok");
        return;
    }
    if (request.method !== "GET") return response.writeHead(405).end();
    if (path === "/sample/chatterbox.wav") return synthesizeSample(response);
    if (["/", "/page.mjs", "/meter.mjs"].includes(path)) {
        return asset(response, directory, path === "/" ? "index.html" : path.slice(1));
    }
    if (/^\/sdk\/(index|client|errors|signaling|types)\.js$/.test(path)) {
        return asset(response, client, path.split("/").pop());
    }
    if (/^\/fixture\/[1-4]\.wav$/.test(path)) {
        return asset(response, scratch, path.split("/").pop());
    }
    response.writeHead(404).end();
}

async function synthesizeSample(response) {
    const upstream = await fetch(`${voxHttpBase}/v1/audio/speech`, {
        method: "POST",
        headers: { authorization: `Bearer ${apiKey}`, "content-type": "application/json" },
        body: JSON.stringify({ ...referenceVoice, input: sentence, response_format: "wav", stream: false }),
        signal: AbortSignal.timeout(60000),
    });
    if (!upstream.ok) return response.writeHead(502).end("Chatterbox WAV synthesis failed");
    const wav = Buffer.from(await upstream.arrayBuffer());
    response.writeHead(200, {
        "content-type": "audio/wav", "content-length": wav.length, "cache-control": "no-store",
    }).end(wav);
}

async function asset(response, root, name) {
    const bytes = await readFile(join(root, name));
    const type = name.endsWith(".wav") ? "audio/wav" :
        name.endsWith(".html") ? "text/html; charset=utf-8" : "text/javascript; charset=utf-8";
    response.writeHead(200, {
        "content-type": type, "content-length": bytes.length, "cache-control": "no-store",
        "x-content-type-options": "nosniff", "referrer-policy": "no-referrer",
    }).end(bytes);
}

server.listen(port, "127.0.0.1", () => console.log(`Listening on http://127.0.0.1:${port}/`));

async function shutdown() {
    for (const { detach } of gateways) detach();
    await Promise.all(gateways.map(({ gateway }) => gateway.close()));
    server.close();
}

for (const signal of ["SIGINT", "SIGTERM"]) process.once(signal, shutdown);
