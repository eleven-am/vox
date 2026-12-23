import { createHash, randomUUID } from "node:crypto";
import { open } from "node:fs/promises";

const REPLY = "I heard your message. This is the Vox compatibility check.";
const TRACKS = ["emotions", "vocal", "sounds"];
export const VOICE = Object.freeze({ model: "kokoro-tts:v1.0", voice: "af_heart" });

function normalizedWords(text) {
    return (text.toLowerCase().replaceAll("’", "'")
        .match(/[\p{L}\p{N}\p{M}]+(?:'[\p{L}\p{N}\p{M}]+)*/gu) ?? []).join(" ");
}

async function readBounded(path, maximum) {
    const file = await open(path, "r");
    try {
        const { size } = await file.stat();
        if (!size || size > maximum) throw new Error("Missing or oversized voiced fixture input");
        const bytes = Buffer.alloc(size);
        let length = 0;
        while (length < size) {
            const { bytesRead } = await file.read(bytes, length, size - length, length);
            if (!bytesRead) throw new Error("Incomplete voiced fixture input");
            length += bytesRead;
        }
        return bytes;
    } finally {
        await file.close();
    }
}

export async function voicedFixture(wav, reference) {
    const [audio, referenceBytes] = await Promise.all([
        readBounded(wav, 3 * 1024 * 1024), readBounded(reference, 64 * 1024),
    ]);
    if (audio.subarray(0, 4).toString() !== "RIFF" || audio.subarray(8, 12).toString() !== "WAVE") {
        throw new Error("Expected a public WAV fixture");
    }
    const expected = normalizedWords(new TextDecoder("utf-8", { fatal: true }).decode(referenceBytes));
    if (!expected) throw new Error("Expected a nonempty reference transcript");
    return {
        audio,
        expected,
        audioSha256: createHash("sha256").update(audio).digest("hex"),
        referenceSha256: createHash("sha256").update(expected).digest("hex"),
    };
}

function validSpan(span, sound) {
    return typeof span?.label === "string" && !!span.label.trim() &&
        Number.isSafeInteger(span.startMs) && Number.isSafeInteger(span.endMs) &&
        0 <= span.startMs && span.startMs < span.endMs &&
        (sound ? typeof span.score === "number" && 0 <= span.score && span.score <= 1 : span.score === undefined);
}

export function completeContext(context) {
    return context?.schemaVersion === 2 && context.status === "complete" &&
        context.unavailable === undefined && TRACKS.every(track =>
            Array.isArray(context[track]) && context[track].every(span => validSpan(span, track === "sounds")));
}

export class VoicedTurn {
    constructor(expected) {
        this.expected = expected;
        this.finals = 0;
        this.correct = false;
        this.context = false;
        this.generationId = randomUUID();
        this.createdVoice = false;
        this.done = false;
        this.failure = null;
        this.closed = false;
        this.unsubscribe = [];
    }

    attach(session) {
        this.unsubscribe.push(session.onTranscript(({ transcript, speechContext }) => {
            this.finals++;
            if (this.finals > 1) return this.fail("duplicate_final");
            this.correct = typeof transcript === "string" && normalizedWords(transcript) === this.expected;
            this.context = completeContext(speechContext);
            if (!this.correct) return this.fail("wrong_final");
            if (!this.context) return this.fail("incomplete_speech_context");
            this.respond(session).catch(() => this.fail("reply_request_failed"));
        }));
        this.unsubscribe.push(session.onResponseCreated(({ generationId, output }) => {
            if (generationId !== this.generationId) return;
            this.createdVoice = output?.model === VOICE.model && output?.voice === VOICE.voice;
            if (!this.createdVoice) this.fail("wrong_voice");
        }));
        this.unsubscribe.push(session.onResponseDone(({ generationId }) => {
            if (generationId === this.generationId) this.done = true;
        }));
        this.unsubscribe.push(session.onResponseCancelled(({ generationId }) => {
            if (generationId === this.generationId) this.fail("reply_cancelled");
        }));
        this.unsubscribe.push(session.onError(() => this.fail("vox_session_error")));
    }

    async respond(session) {
        const generationId = this.generationId;
        const result = await session.startResponseAndWait({
            generationId, timeoutMs: 4000, output: VOICE,
        });
        if (!result.accepted) return this.fail("reply_rejected");
        if (result.generationId !== generationId) this.fail("reply_generation_mismatch");
        if (this.failure || this.closed) {
            if (!this.closed) session.cancelResponse({ generationId: result.generationId });
            return;
        }
        session.appendResponseText(REPLY, { generationId });
        session.commitResponse({ generationId });
    }

    fail(reason) {
        this.failure ??= reason;
    }

    close() {
        this.closed = true;
        for (const unsubscribe of this.unsubscribe.splice(0)) unsubscribe();
    }

    observation() {
        return {
            finals: this.finals,
            correct: this.correct,
            context: this.context,
            created_voice: this.createdVoice,
            done: this.done,
            failure: this.failure,
            closed: this.closed,
        };
    }
}

export function voicedPass(report, browser) {
    return !report.failure && report.finals === 1 && report.correct && report.context &&
        report.created_voice && report.done && report.closed &&
        Number.isFinite(browser.lastWordToAudioMs) && browser.lastWordToAudioMs >= 0;
}
