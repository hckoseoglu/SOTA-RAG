"""Path B: Qwen2.5-Omni (served on Colab) as the audio-driven trigger — CLAUDE.md §13.

A stateless HTTP client to the Colab endpoint (notebooks/qwen_omni_colab.ipynb):
    POST /generate {prompt, audio_b64?, max_new_tokens} -> {text}

`QwenWebTrigger` is a drop-in for `trigger.WebTrigger`, but instead of the partial
TEXT it feeds the partial-utterance **audio** (sliced to [0..t_b]) to Qwen-Omni's
native encoder (its ASR is built in). The previous query `Q_prev` rides in the prompt
text, so the server stays stateless. The prompt is an audio-adapted H.6
(`web_stream_audio.txt`): the verbatim H.6 ends in a text `### Query` slot that a
non-fine-tuned audio model reads literally ("you haven't provided the question"),
ignoring the attached audio — so we foreground the audio. This is the prompted-
approximation analogue of the Claude structured-output fix (CLAUDE.md §2); off-the-shelf
Qwen is *prompted*, not the paper's fine-tuned Model-Triggered model.
"""
from __future__ import annotations

import asyncio
import json
import urllib.request

from . import config, prompts
from .trigger import parse_web_trigger


class QwenOmniClient:
    """Async client for the Colab `/generate` endpoint (blocking POST off the loop)."""

    def __init__(self, url: str | None = None, timeout: float = config.QWEN_TIMEOUT) -> None:
        url = url or config.QWEN_OMNI_URL
        if not url:
            raise RuntimeError(
                "QWEN_OMNI_URL not set — export the Colab ngrok URL "
                "(e.g. QWEN_OMNI_URL=https://xxx.ngrok-free.dev)."
            )
        self.url = url.rstrip("/")
        self.timeout = timeout

    async def generate(
        self, prompt: str, audio_b64: str | None = None,
        max_new_tokens: int = config.QWEN_MAX_TOKENS,
    ) -> str:
        return await asyncio.to_thread(self._post, prompt, audio_b64, max_new_tokens)

    def _post(self, prompt: str, audio_b64: str | None, max_new_tokens: int) -> str:
        body: dict = {"prompt": prompt, "max_new_tokens": max_new_tokens}
        if audio_b64:
            body["audio_b64"] = audio_b64
        req = urllib.request.Request(
            self.url + "/generate",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "ngrok-skip-browser-warning": "true"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["text"]


class QwenWebTrigger:
    """Audio-driven streaming trigger backed by Qwen-Omni (drop-in for WebTrigger)."""

    uses_audio = True

    def __init__(self, client: QwenOmniClient) -> None:
        self.client = client

    async def streaming_query(
        self, partial_text: str, query_time: str, prev_query: str | None,
        audio_b64: str | None = None,
    ) -> str | None:
        """Per-block decision from the partial AUDIO + Q_prev. None => NO_QUERY."""
        prompt = prompts.fill(
            "web_stream_audio",
            query_time=query_time,
            prev_web_query=prev_query if prev_query else "None",
        )
        raw = await self.client.generate(prompt, audio_b64=audio_b64)
        return parse_web_trigger(raw)

    async def open_query(
        self, full_text: str, query_time: str, audio_b64: str | None = None
    ) -> str:
        """Open-book query from the full AUDIO. Always a query (fall back to the text)."""
        prompt = prompts.fill("web_open_audio", query_time=query_time)
        raw = await self.client.generate(prompt, audio_b64=audio_b64)
        return parse_web_trigger(raw) or full_text
