import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { test } from "node:test";
import { completeContext, VoicedTurn, voicedPass } from "./voiced.mjs";

class FixtureSession extends EventEmitter {
    constructor() {
        super();
        this.commands = [];
    }

    subscribe(event, handler) {
        this.on(event, handler);
        return () => this.off(event, handler);
    }
    onTranscript(handler) { return this.subscribe("transcript", handler); }
    onResponseCreated(handler) { return this.subscribe("created", handler); }
    onResponseDone(handler) { return this.subscribe("done", handler); }
    onResponseCancelled(handler) { return this.subscribe("cancelled", handler); }
    onError(handler) { return this.subscribe("error", handler); }
    async startResponseAndWait({ generationId, output }) {
        this.emit("created", { generationId, output });
        this.commands.push("start");
        return { accepted: true, generationId };
    }
    appendResponseText() { this.commands.push("append"); }
    commitResponse() { this.commands.push("commit"); }
    cancelResponse() { this.commands.push("cancel"); }
}

const context = {
    schemaVersion: 2, status: "complete", emotions: [], vocal: [],
    sounds: [{ label: "speech", startMs: 100, endMs: 200, score: 0.9 }],
};

test("valid final uses the expected voice and waits for matching completion, media, and close", async () => {
    const turn = new VoicedTurn("d'accord café");
    const session = new FixtureSession();
    turn.attach(session);
    session.emit("transcript", { transcript: "D’accord, café.", speechContext: context });
    await Promise.resolve();
    assert.deepEqual(session.commands, ["start", "append", "commit"]);
    session.emit("done", { generationId: "another-reply" });
    assert.equal(turn.observation().done, false);
    session.emit("done", { generationId: turn.generationId });
    assert.equal(voicedPass(turn.observation(), { lastWordToAudioMs: 200 }), false);
    turn.close();
    for (const badAudio of [null, -20, Infinity]) {
        assert.equal(voicedPass(turn.observation(), { lastWordToAudioMs: badAudio }), false);
    }
    assert.equal(voicedPass(turn.observation(), { lastWordToAudioMs: 200 }), true);
    assert.doesNotMatch(JSON.stringify(turn.observation()), /café|speech"/);
    session.emit("transcript", { transcript: "D’accord, café.", speechContext: context });
    assert.equal(turn.observation().finals, 1);
});

test("duplicate final during acknowledgement cancels the accepted generation", async () => {
    const turn = new VoicedTurn("correct words");
    const session = new FixtureSession();
    turn.attach(session);
    const transcript = { transcript: "correct words", speechContext: context };
    session.emit("transcript", transcript);
    session.emit("transcript", transcript);
    await Promise.resolve();
    assert.deepEqual(session.commands, ["start", "cancel"]);
    assert.equal(turn.observation().failure, "duplicate_final");
    assert.equal(voicedPass(turn.observation(), { lastWordToAudioMs: 200 }), false);
});

test("wrong final or failed context sends no response", async () => {
    for (const [transcript, speechContext, failure] of [
        ["bad text", context, "wrong_final"],
        ["correct words", { ...context, status: "failed" }, "incomplete_speech_context"],
    ]) {
        const turn = new VoicedTurn("correct words");
        const session = new FixtureSession();
        turn.attach(session);
        session.emit("transcript", { transcript, speechContext });
        await Promise.resolve();
        assert.equal(turn.observation().failure, failure);
        assert.deepEqual(session.commands, []);
    }
});

test("speech context rejects missing tracks, unavailable tracks, and malformed spans", () => {
    assert.equal(completeContext(context), true);
    for (const malformed of [
        undefined, { ...context, vocal: undefined }, { ...context, unavailable: ["speaker"] },
        { ...context, sounds: [{ ...context.sounds[0], score: Infinity }] },
        { ...context, sounds: [{ ...context.sounds[0], endMs: 100 }] },
    ]) assert.equal(completeContext(malformed), false);
});
