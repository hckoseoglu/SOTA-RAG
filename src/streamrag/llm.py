"""Thin async wrapper around the Anthropic API (CLAUDE.md §8).

All model calls go through `LLM.complete`, so the trigger/answer/judge models can
be swapped via config.py alone. Tests inject a fake satisfying `LLMClient`.
"""
from __future__ import annotations

import os
from typing import Protocol


class LLMClient(Protocol):
    async def complete(
        self, *, model: str, prompt: str, system: str | None = None,
        temperature: float = 0.0, max_tokens: int = 256,
        output_schema: dict | None = None,
    ) -> str: ...


class LLM:
    """Real client backed by anthropic.AsyncAnthropic."""

    def __init__(self, api_key: str | None = None) -> None:
        from anthropic import AsyncAnthropic  # imported lazily so tests need no SDK

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY not set. Add it to .env or the environment."
            )
        self._client = AsyncAnthropic(api_key=key)

    async def complete(
        self, *, model: str, prompt: str, system: str | None = None,
        temperature: float = 0.0, max_tokens: int = 256,
        output_schema: dict | None = None,
    ) -> str:
        kwargs: dict = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system is not None:
            kwargs["system"] = system
        if output_schema is not None:
            # Structured outputs = Anthropic's constrained decoding: the response is
            # guaranteed valid JSON matching the schema (no markdown preamble).
            kwargs["output_config"] = {
                "format": {"type": "json_schema", "schema": output_schema}
            }
        resp = await self._client.messages.create(**kwargs)
        parts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
        return "".join(parts).strip()
