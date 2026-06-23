"""Per-block query-generation decision (prompted LLM) + NO_QUERY parsing.

This approximates the paper's fine-tuned Model-Triggered model by prompting an LLM
with the paper's streaming query-extraction prompt (H.6 web). It conditions on the
input-so-far and the most recent non-empty query (Previous Result) and emits either
NO_QUERY (nothing new) or a new web query.

Upgrade path: replace these LLM calls with a fine-tuned Qwen-Omni checkpoint.
"""
from __future__ import annotations

import json

from . import config, prompts
from .llm import LLMClient

NO_QUERY = "NO_QUERY"


def _web_query_schema(allow_no_query: bool) -> dict:
    """JSON schema for structured-output (constrained) trigger decoding.

    Forcing the model to fill a single `web_query` field stops chatty models from
    emitting markdown reasoning around the query — the terseness the paper's
    fine-tuned trigger had by construction.
    """
    desc = "The rewritten, concise web search query."
    if allow_no_query:
        desc += (
            " Output the exact string NO_QUERY if the new query would be the same as "
            "the Previous Result (i.e. nothing new to retrieve)."
        )
    return {
        "type": "object",
        "properties": {"web_query": {"type": "string", "description": desc}},
        "required": ["web_query"],
        "additionalProperties": False,
    }


def _extract_web_query(raw: str) -> str:
    """Pull the web_query field out of the structured-output JSON (tolerant fallback)."""
    try:
        return str(json.loads(raw).get("web_query", "")).strip()
    except Exception:
        return raw.strip()


def parse_web_trigger(raw: str) -> str | None:
    """Return the new query, or None if the model said NO_QUERY / produced nothing."""
    s = raw.strip()
    # strip common wrappers/quotes the model may add
    s = s.strip("`").strip().strip('"').strip("*").strip()
    if not s:
        return None
    upper = s.upper()
    # NO_QUERY may appear bare, quoted, or as a standalone token
    if upper == NO_QUERY or NO_QUERY in upper.replace("*", " ").split():
        return None
    return s


class WebTrigger:
    # Claude reads the partial TEXT; it ignores audio (see QwenWebTrigger for the
    # audio backend). `uses_audio` lets the pipeline know whether to slice audio.
    uses_audio = False

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    async def streaming_query(
        self, partial_text: str, query_time: str, prev_query: str | None,
        audio_b64: str | None = None,
    ) -> str | None:
        """Streaming decision for one block (H.6). None => NO_QUERY (keep prev)."""
        prompt = prompts.fill(
            "web_stream",
            query=partial_text,
            query_time=query_time,
            prev_web_query=prev_query if prev_query else "None",
        )
        raw = await self.llm.complete(
            model=config.TRIGGER_MODEL,
            prompt=prompt,
            temperature=config.TRIGGER_TEMPERATURE,
            max_tokens=config.TRIGGER_MAX_TOKENS,
            output_schema=_web_query_schema(allow_no_query=True),
        )
        return parse_web_trigger(_extract_web_query(raw))

    async def open_query(
        self, full_text: str, query_time: str, audio_b64: str | None = None
    ) -> str:
        """Open-book query generation after input ends (H.5). Always a query."""
        prompt = prompts.fill("web_open", query=full_text, query_time=query_time)
        raw = await self.llm.complete(
            model=config.TRIGGER_MODEL,
            prompt=prompt,
            temperature=config.TRIGGER_TEMPERATURE,
            max_tokens=config.TRIGGER_MAX_TOKENS,
            output_schema=_web_query_schema(allow_no_query=False),
        )
        return _extract_web_query(raw).strip('"').strip()
