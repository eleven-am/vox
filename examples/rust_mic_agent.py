import asyncio
import json
from collections import deque
from contextlib import aclosing
from dataclasses import dataclass
from time import monotonic

import httpx

BASE_URL = "https://litellm.horus.maix.ovh/v1/"
MODEL = "osiris/foundation"
SYSTEM_PROMPT = "Reply conversationally in short, plain spoken sentences. Use earlier turns when relevant."
HISTORY_TURNS = 8
HISTORY_TEXT_LIMIT = 4_000
VOX_REPLY_BYTES = 4096


class LiteLLM:
    def __init__(self, api_key, *, transport=None):
        if not api_key or not api_key.strip():
            raise ValueError("Set OPENAI_API_KEY before starting the LiteLLM test agent")
        self.client = httpx.AsyncClient(
            base_url=BASE_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15,
            trust_env=False,
            transport=transport,
        )

    async def stream(self, messages):
        body = {
            "model": MODEL,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, *messages],
            "stream": True,
            "max_tokens": 128,
        }
        try:
            async with self.client.stream("POST", "chat/completions", json=body) as response:
                response.raise_for_status()
                if not response.headers.get("content-type", "").startswith("text/event-stream"):
                    raise RuntimeError("LiteLLM did not return a reply stream")
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line.removeprefix("data:").strip()
                    if payload == "[DONE]":
                        return
                    delta = reply_delta(json.loads(payload))
                    if delta:
                        yield delta
        except httpx.HTTPStatusError as error:
            raise RuntimeError(f"LiteLLM {MODEL} returned HTTP {error.response.status_code}") from None
        except (httpx.RequestError, ValueError, KeyError, TypeError):
            raise RuntimeError(f"LiteLLM {MODEL} reply stream failed") from None
        raise RuntimeError("LiteLLM closed the reply before completion")

    async def close(self):
        await self.client.aclose()


def reply_delta(event):
    if not isinstance(event, dict):
        raise ValueError("invalid stream event")
    if "error" in event:
        raise RuntimeError("LiteLLM reported a streaming error")
    choices = event["choices"]
    if not isinstance(choices, list):
        raise ValueError("invalid stream choices")
    if not choices:
        return None
    choice = choices[0]
    if not isinstance(choice, dict) or not isinstance(choice.get("delta"), dict):
        raise ValueError("invalid stream delta")
    content = choice["delta"].get("content")
    if content is not None and not isinstance(content, str):
        raise ValueError("stream content is not text")
    return content


class Draft:
    def __init__(self, model, messages):
        self.messages = messages
        self.started = monotonic()
        self.text = ""
        self.ready_at = None
        self._task = asyncio.create_task(self._collect(model))
        self._task.add_done_callback(self._observe_error)

    @staticmethod
    def _observe_error(task):
        if not task.cancelled():
            task.exception()

    async def _collect(self, model):
        byte_count = 0
        try:
            async with asyncio.timeout(20), aclosing(model.stream(self.messages)) as stream:
                async for delta in stream:
                    byte_count += len(delta.encode("utf-8"))
                    if byte_count > VOX_REPLY_BYTES:
                        raise RuntimeError("LiteLLM reply exceeded Vox's 4 KiB text limit")
                    self.text += delta
        except TimeoutError:
            raise RuntimeError("LiteLLM reply timed out") from None
        except UnicodeEncodeError:
            raise RuntimeError("LiteLLM reply was not valid Unicode") from None
        if not self.text.strip():
            raise RuntimeError("LiteLLM returned no reply text")
        self.ready_at = monotonic()

    @property
    def failed(self):
        return self._task.done() and not self._task.cancelled() and self._task.exception() is not None

    def completed_text(self):
        if not self._task.done():
            return None
        if self._task.cancelled():
            raise RuntimeError("LiteLLM draft was cancelled")
        self._task.result()
        return self.text

    def cancel(self):
        self._task.cancel()

    async def close(self):
        self.cancel()
        await asyncio.gather(self._task, return_exceptions=True)


@dataclass(frozen=True)
class PreviewDraft:
    id: int
    draft: Draft


@dataclass
class HistoryTurn:
    user: str
    assistant: str | None = None


class Agent:
    def __init__(self, model, replies, report, *, previews):
        self.model = model
        self.replies = replies
        self.report = report
        self.previews = previews
        self._preview = None
        self._history = deque(maxlen=HISTORY_TURNS)

    def _messages(self, transcript):
        messages = []
        for turn in self._history:
            messages.append({"role": "user", "content": turn.user})
            if turn.assistant is not None:
                messages.append({"role": "assistant", "content": turn.assistant})
        messages.append({"role": "user", "content": transcript})
        return tuple(messages)

    def preview(self, event):
        if self.previews:
            self.speech_resumed()
            self._preview = PreviewDraft(event.preview_id, Draft(self.model, self._messages(event.transcript)))

    def revoke(self, preview_id):
        if self._preview is not None and self._preview.id == preview_id:
            self._preview.draft.cancel()
            self._preview = None
            self.report("Draft discarded: speech resumed.")

    def speech_resumed(self):
        if self._preview is not None:
            self.revoke(self._preview.id)

    def commit(self, final, speech_end, *, received_at=None):
        committed_at = monotonic() if received_at is None else received_at
        skipped = self.replies.discard_waiting()
        if skipped:
            self.report(f"Replies skipped before playback: {skipped} (newer final transcript).")
        messages = self._messages(final.transcript)
        turn = HistoryTurn(final.transcript[:HISTORY_TEXT_LIMIT])
        self._history.append(turn)
        preview, self._preview = self._preview, None
        if preview is None:
            draft = Draft(self.model, messages)
        elif final.HasField("preview_id") and final.preview_id == preview.id and messages == preview.draft.messages:
            if preview.draft.failed:
                self.report("Preview request failed; retrying using final text.")
                draft = Draft(self.model, messages)
            else:
                draft = preview.draft
        else:
            preview.draft.cancel()
            draft = Draft(self.model, messages)
        self.replies.enqueue_draft(draft, turn=turn, speech_end=speech_end, committed_at=committed_at)

    def reply_finished(self, reply):
        reply.turn.assistant = reply.draft.text[:HISTORY_TEXT_LIMIT]

    async def close(self):
        preview, self._preview = self._preview, None
        if preview is not None:
            await preview.draft.close()
        self._history.clear()
        await self.model.close()
