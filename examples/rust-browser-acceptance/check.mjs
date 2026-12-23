import { createRequire } from "node:module";
import { join } from "node:path";
import { writeFile } from "node:fs/promises";
import { bargeOpening, bargeReply, referenceVoice } from "./comparison.mjs";

const require = createRequire(join(process.env.VOX_BROWSER_DEPENDENCIES, "package.json"));
const { chromium } = require("playwright-core");
const browser = await chromium.launch({
    executablePath: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    headless: true,
    args: ["--autoplay-policy=no-user-gesture-required"],
});
const page = await browser.newPage();
const expected = {
    1: "what is the capital of france",
    2: "name one moon that orbits jupiter",
    3: "say one interesting fact about mars but keep it short",
};
const normalize = text => text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
const url = `http://127.0.0.1:${process.env.VOX_BROWSER_PORT ?? "5178"}/`;
let passed = 0;
const pairedTrials = 6;
const comparison = process.env.VOX_BROWSER_CHATTERBOX_COMPARE === "1";
const chatterboxBarge = process.env.VOX_BROWSER_CHATTERBOX_BARGE === "1";
const diagnostic = !comparison && !!process.env.VOX_BROWSER_DIAGNOSE;
const repeats = comparison ? 3 : diagnostic ? 1 : pairedTrials;
try {
    const trials = comparison ? [[1, true], [1, true], [1, true]] : process.env.VOX_BROWSER_DIAGNOSE ? [[1, false]] :
        [[1, false], [1, false], [1, true], [2, true], [2, false], [3, false], [3, true]];
    if (comparison) {
        const wav = await fetch(new URL("/sample/chatterbox.wav", url), { signal: AbortSignal.timeout(65000) });
        const bytes = Buffer.from(await wav.arrayBuffer());
        if (!wav.ok || bytes.subarray(0, 4).toString() !== "RIFF" || bytes.subarray(8, 12).toString() !== "WAVE") {
            throw new Error("Chatterbox HTTP WAV was not available");
        }
    }
    for (const [index, [fixture, enabled]] of trials.entries()) {
        await page.goto(url);
        const diagnostics = [];
        const report = error => diagnostics.push(error.message);
        page.on("pageerror", report);
        let error = null;
        let before = null;
        try {
            await page.evaluate(options => window.voxAcceptance.connect(options), {
                fixture, enabled, compare: comparison, sampleOnly: comparison,
            });
            if (comparison) {
                before = await page.evaluate(() => window.voxAcceptance.stats());
                if (index === 0 && process.env.VOX_BROWSER_CAPTURE) {
                    await page.evaluate(() => { window.finishCapture = window.voxAcceptance.captureSample(); });
                }
                await page.locator("#play-sample").click({ timeout: 5000 });
            }
            await page.waitForFunction(() => window.voxAcceptance.snapshot()?.lastWordToAudioMs != null,
                null, { timeout: 23000 });
            await page.waitForFunction(() => window.voxAcceptance.snapshot()?.events.some(event =>
                event.kind === "response.done"), null, { timeout: 10000 });
            if (comparison && index === 0 && process.env.VOX_BROWSER_CAPTURE) {
                await page.waitForTimeout(300);
                const bytes = await page.evaluate(() => window.finishCapture());
                await writeFile(process.env.VOX_BROWSER_CAPTURE, Buffer.from(bytes), { flag: "wx" });
            }
        } catch (failure) {
            error = failure.message.split("\n")[0];
        }
        const trial = await page.evaluate(() => window.voxAcceptance.snapshot());
        const stats = await page.evaluate(() => window.voxAcceptance.stats());
        await page.evaluate(() => window.voxAcceptance.disconnect());
        page.off("pageerror", report);
        const correct = !!trial?.final && normalize(trial.final.transcript) === expected[fixture];
        const session = trial?.events.find(event => event.kind === "session.created");
        const noFatal = !trial?.events.some(event => event.kind === "error" ||
            (event.kind === "session_error" && !event.recoverable));
        const noUnexpectedPreview = enabled || !trial?.events.some(event => event.kind === "turn.preview");
        const oneFinal = trial?.events.filter(event => event.kind === "final").length === 1;
        const reply = trial?.events.find(event => event.kind === "response.created");
        const voiceVerified = !comparison || (reply?.output?.model === referenceVoice.model && reply?.output?.voice === referenceVoice.voice);
        const matched = comparison ? voiceVerified && !trial?.final : correct && oneFinal;
        const accepted = !error && !diagnostics.length && trial?.connected && session?.turn_previews === enabled &&
            matched && !trial.cutoff && Number.isFinite(trial.lastWordToAudioMs) &&
            trial.lastWordToAudioMs >= 0 && noFatal && noUnexpectedPreview;
        if ((comparison || diagnostic || index) && accepted) passed++;
        console.log(JSON.stringify({
            index, fixture, enabled, expected: expected[fixture], error, diagnostics, before, stats, ...trial,
            correct, accepted: !!accepted,
        }));
        if (error && !trial?.connected) break;
    }
    if ((!comparison || chatterboxBarge) && passed > 0) {
        await page.goto(url);
        let error = null;
        try {
            await page.evaluate(chatterbox => window.voxAcceptance.connect({ fixture: 1, enabled: true, barge: true, chatterbox }), chatterboxBarge);
            await page.waitForFunction(() => window.voxAcceptance.snapshot()?.events.some(event =>
                event.kind === "response.done"), null, { timeout: 23000 });
        } catch (failure) {
            error = failure.message.split("\n")[0];
        }
        const trial = await page.evaluate(() => window.voxAcceptance.snapshot());
        await page.evaluate(() => window.voxAcceptance.disconnect());
        const cancelled = trial?.events.find(event => event.kind === "response.cancelled");
        const done = trial?.events.find(event => event.kind === "response.done");
        const resolvedAt = trial?.events.findIndex(event =>
            event.kind === "response.spoken_text.resolved" && event.id === cancelled?.id) ?? -1;
        const nextFinal = trial?.events.findLastIndex(event => event.kind === "final") ?? -1;
        const spoken = trial?.events[resolvedAt]?.text;
        const saved = trial?.events.some(event =>
            event.kind === "spoken_history" && event.id === cancelled?.id && event.saved);
        const voiceVerified = !chatterboxBarge || trial?.events.find(event =>
            event.kind === "response.created" && event.id === cancelled?.id)?.output?.model === referenceVoice.model;
        const accepted = !error && voiceVerified && cancelled?.id && done?.id && cancelled.id !== done.id &&
            resolvedAt > trial.events.indexOf(cancelled) && resolvedAt < nextFinal &&
            typeof spoken === "string" && spoken.startsWith(bargeOpening) &&
            bargeReply.startsWith(spoken) && !spoken.includes("Moonlight") && saved &&
            trial.events.some(event => event.kind === "interruption.detected");
        console.log(JSON.stringify({ kind: "barge_in", error, accepted: !!accepted, ...trial }));
        if (!accepted) process.exitCode = 1;
    }
} finally {
    await browser.close();
}
if (passed !== repeats) process.exitCode = 1;
