"""Answer generation — fuse the full question + retrieved results (CLAUDE.md §4).

closed_book uses H.1 (no references); open_book and streaming use H.2 with the
web (and, in the upgrade path, KG) reference slots filled.
"""
from __future__ import annotations

from . import config, prompts
from .llm import LLMClient
from .tools import ToolResult


class Responder:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    async def closed_book(self, question: str, query_time: str) -> str:
        prompt = prompts.fill("closed_book", query=question, query_time=query_time)
        return await self._answer(prompt)

    async def open_book(
        self, question: str, query_time: str, web: ToolResult | None, kg: ToolResult | None = None
    ) -> str:
        prompt = prompts.fill(
            "open_book_answer",
            query=question,
            query_time=query_time,
            web_results=web.render() if web else "(no results)",
            kg_response=kg.render() if kg else "(no results)",
        )
        return await self._answer(prompt)

    async def _answer(self, prompt: str) -> str:
        return await self.llm.complete(
            model=config.ANSWER_MODEL,
            prompt=prompt,
            temperature=config.ANSWER_TEMPERATURE,
            max_tokens=config.ANSWER_MAX_TOKENS,
        )
