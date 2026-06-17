"""Tool interface + mock Web/KG tools (async, cancellable) — CLAUDE.md §2, §3.

A tool's *content* is real (BM25 over the CRAG corpus) but its *latency* is mock:
each run awaits a (scaled) sleep so it is genuinely in-flight and cancellable via
asyncio, while the latency MATH (metrics.py) uses the injected constant, not the
real sleep. Only the WebTool is wired for v1; KGTool is a stub for the upgrade path.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Protocol

from . import config
from .corpus import Hit, WebCorpus


@dataclass
class ToolResult:
    query: str
    source: str  # "web" | "kg"
    hits: list[Hit] = field(default_factory=list)

    def render(self) -> str:
        """Format hits as the reference block fed to the answer prompt."""
        if not self.hits:
            return "(no results)"
        return "\n".join(
            f"[{i}] {h.doc.text}" for i, h in enumerate(self.hits, 1)
        )


class Tool(Protocol):
    name: str

    async def run(self, query: str) -> ToolResult: ...


class WebTool:
    name = "web"

    def __init__(
        self,
        corpus: WebCorpus,
        top_k: int = config.TOP_K,
        latency: float = config.MOCK_TOOL_LATENCY,
        time_scale: float = config.TOOL_TIME_SCALE,
    ) -> None:
        self.corpus = corpus
        self.top_k = top_k
        self.latency = latency
        self.time_scale = time_scale

    async def run(self, query: str) -> ToolResult:
        hits = self.corpus.search(query, self.top_k)  # fast, synchronous
        await asyncio.sleep(self.latency * self.time_scale)  # mock latency; cancellable
        return ToolResult(query=query, source=self.name, hits=hits)


class KGTool:
    """Stub for the documented upgrade path (CRAG mock KG API). Not used in web-only v1."""

    name = "kg"

    def __init__(self, latency: float = config.MOCK_TOOL_LATENCY, time_scale: float = config.TOOL_TIME_SCALE) -> None:
        self.latency = latency
        self.time_scale = time_scale

    async def run(self, query: str) -> ToolResult:
        await asyncio.sleep(self.latency * self.time_scale)
        return ToolResult(query=query, source=self.name, hits=[])
