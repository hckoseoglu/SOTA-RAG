"""Run one query end-to-end in a given mode (CLAUDE.md §3, §4, §8).

Modes (single `mode` parameter):
  - closed_book : answer from model knowledge only (H.1), no tool.
  - open_book   : generate the query only AFTER input ends, wait full tool latency.
  - streaming   : Model-Triggered loop — per block decide NO_QUERY vs a new query,
                  cancel-on-new-query (single thread), commit early, answer at end.

Latency is computed on the simulated clock (metrics.py): commit time comes from the
block index at which the final query was dispatched; tool latency is the injected
constant; query/answer gen use the configured simulated constants.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from . import config, metrics
from .audio import AudioQuestion, wav_prefix_b64
from .response import Responder
from .streaming import stream_blocks, stream_blocks_from_timings, t_end
from .thread_manager import ThreadManager
from .tools import ToolResult, WebTool
from .trigger import WebTrigger

Mode = Literal["closed_book", "open_book", "streaming"]


@dataclass
class BlockDecision:
    index: int
    text: str
    decision: str  # "NO_QUERY" or the new query


@dataclass
class QueryResult:
    item_id: str
    mode: str
    question: str
    prediction: str
    committed_query: str | None
    commit_block: int | None
    commit_time: float | None
    t_end: float
    overlap_seconds: float
    user_latency: float
    open_book_latency: float
    pct_savings: float
    max_threads: int
    fired_queries: list[str] = field(default_factory=list)
    cancelled_queries: list[str] = field(default_factory=list)
    trace: list[BlockDecision] = field(default_factory=list)


class Pipeline:
    def __init__(
        self,
        web_tool: WebTool,
        trigger: WebTrigger,
        responder: Responder,
        audio_timings: dict[str, AudioQuestion] | None = None,
    ) -> None:
        self.web_tool = web_tool
        self.trigger = trigger
        self.responder = responder
        # Path A: when provided (and an item is present), streaming blocks are driven
        # by the real spoken timeline instead of the flat one-word-per-block clock.
        self.audio_timings = audio_timings or {}

    # ---- audio helpers (Path B: only sliced when the trigger reads audio) ------
    def _prefix_audio(self, aq: AudioQuestion | None, seconds: float) -> str | None:
        if not getattr(self.trigger, "uses_audio", False) or aq is None or not aq.wav:
            return None
        return wav_prefix_b64(config.AUDIO_DIR / aq.wav, seconds)

    def _full_audio(self, aq: AudioQuestion | None) -> str | None:
        if not getattr(self.trigger, "uses_audio", False) or aq is None or not aq.wav:
            return None
        return wav_prefix_b64(config.AUDIO_DIR / aq.wav, None)

    async def run(self, item: dict, mode: Mode) -> QueryResult:
        if mode == "closed_book":
            return await self._closed_book(item)
        if mode == "open_book":
            return await self._open_book(item)
        if mode == "streaming":
            return await self._streaming(item)
        raise ValueError(f"unknown mode: {mode}")

    # ---- closed book ---------------------------------------------------------
    async def _closed_book(self, item: dict) -> QueryResult:
        question, qtime = item["question"], item["query_time"]
        prediction = await self.responder.closed_book(question, qtime)
        ob_lat = metrics.open_book_first_token(
            config.MOCK_TOOL_LATENCY, config.RESPONSE_GEN_LATENCY, config.ENDPOINT_LATENCY
        )
        lat = metrics.closed_book_first_token(
            config.CLOSED_BOOK_RESPONSE_GEN_LATENCY, config.ENDPOINT_LATENCY
        )
        return QueryResult(
            item_id=item["id"], mode="closed_book", question=question, prediction=prediction,
            committed_query=None, commit_block=None, commit_time=None,
            t_end=t_end(question), overlap_seconds=0.0,
            user_latency=lat, open_book_latency=ob_lat,
            pct_savings=metrics.pct_tool_latency_savings(lat, ob_lat, config.MOCK_TOOL_LATENCY),
            max_threads=0,
        )

    # ---- open book -----------------------------------------------------------
    async def _open_book(self, item: dict) -> QueryResult:
        question, qtime = item["question"], item["query_time"]
        aq = self.audio_timings.get(item["id"]) if config.USE_AUDIO_TIMELINE else None
        audio_b64 = self._full_audio(aq)
        query = await self.trigger.open_query(question, qtime, audio_b64=audio_b64)
        tm = ThreadManager(self.web_tool)
        await tm.submit(query)
        result = await tm.result()
        prediction = await self.responder.open_book(question, qtime, web=result)
        lat = metrics.open_book_first_token(
            config.MOCK_TOOL_LATENCY, config.RESPONSE_GEN_LATENCY, config.ENDPOINT_LATENCY
        )
        te = t_end(question)
        return QueryResult(
            item_id=item["id"], mode="open_book", question=question, prediction=prediction,
            committed_query=query, commit_block=None, commit_time=te, overlap_seconds=0.0,
            t_end=te, user_latency=lat, open_book_latency=lat, pct_savings=0.0,
            max_threads=tm.max_concurrent, fired_queries=list(tm.fired),
        )

    # ---- streaming (Model-Triggered) -----------------------------------------
    async def _streaming(self, item: dict) -> QueryResult:
        question, qtime = item["question"], item["query_time"]
        # Path A: drive blocks from the real spoken timeline when audio timings exist.
        aq = self.audio_timings.get(item["id"]) if config.USE_AUDIO_TIMELINE else None
        if aq is not None:
            blocks = stream_blocks_from_timings(aq.words, aq.duration)
            te = aq.duration
        else:
            blocks = stream_blocks(question)
            te = t_end(question)

        tm = ThreadManager(self.web_tool)
        trace: list[BlockDecision] = []
        prev_query: str | None = None
        commit_block: int | None = None
        last_block: int = 0
        prev_text: str = ""

        for block in blocks:
            last_block = block.index
            # Skip pause/empty blocks: no new words -> decision unchanged (NO_QUERY).
            if not block.text or block.text == prev_text:
                continue
            prev_text = block.text
            # Path B: feed the audio heard so far ([0..t_b]) to an audio trigger.
            audio_b64 = self._prefix_audio(aq, block.t_emit)
            q = await self.trigger.streaming_query(block.text, qtime, prev_query, audio_b64=audio_b64)
            trace.append(BlockDecision(block.index, block.text, q or "NO_QUERY"))
            if q is not None and q != prev_query:
                await tm.submit(q)  # cancel-on-new-query: only one thread runs
                prev_query = q
                commit_block = block.index

        # Fallback: a totally silent trigger never committed — fire the full query
        # at input end (open-book timing) so accuracy isn't lost to a silent trigger.
        if not tm.fired:
            prev_query = await self.trigger.open_query(question, qtime, audio_b64=self._full_audio(aq))
            await tm.submit(prev_query)
            commit_block = last_block

        result: ToolResult | None = await tm.result()
        prediction = await self.responder.open_book(question, qtime, web=result)

        # Commit time = the committed block's boundary, capped at the true input end
        # (the final audio block can extend past where the user actually stopped).
        commit_time = min((commit_block or last_block) * config.BLOCK_SECONDS, te)
        lat = metrics.streaming_first_token(
            commit_time, te, config.MOCK_TOOL_LATENCY, config.RESPONSE_GEN_LATENCY
        )
        ob_lat = metrics.open_book_first_token(
            config.MOCK_TOOL_LATENCY, config.RESPONSE_GEN_LATENCY, config.ENDPOINT_LATENCY
        )
        return QueryResult(
            item_id=item["id"], mode="streaming", question=question, prediction=prediction,
            committed_query=prev_query, commit_block=commit_block, commit_time=commit_time,
            t_end=te,
            overlap_seconds=metrics.commit_overlap_seconds(commit_time, te, config.MOCK_TOOL_LATENCY),
            user_latency=lat, open_book_latency=ob_lat,
            pct_savings=metrics.pct_tool_latency_savings(lat, ob_lat, config.MOCK_TOOL_LATENCY),
            max_threads=tm.max_concurrent,
            fired_queries=list(tm.fired), cancelled_queries=list(tm.cancelled), trace=trace,
        )
