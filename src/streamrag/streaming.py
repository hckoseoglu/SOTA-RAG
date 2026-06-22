"""Block-wise partial-input simulator (CLAUDE.md §2, §3).

Two block sources, same `Block` shape:
  - `stream_blocks` (text mode): reveal one word per ~500 ms block; emission time is
    b * BLOCK_SECONDS on a flat simulated clock. This is the v1 simulator.
  - `stream_blocks_from_timings` (Path A, speech): split the *real* audio timeline
    into 500 ms blocks; block b exposes every word fully spoken by t = b*BLOCK_SECONDS
    (words straddling the boundary are excluded, per the paper), with t_end = the true
    audio duration. Variable pacing + pauses yield realistic, variable overlap windows.

Upgrade path: feed the audio prefixes to a speech model (Qwen-Omni) — CLAUDE.md §13.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator

from . import config
from .audio import WordTiming


@dataclass
class Block:
    index: int       # 1-based block number b
    word: str        # the newly revealed word
    text: str        # cumulative prefix Q_1:b
    t_emit: float    # simulated emission time (seconds)
    is_last: bool


def stream_blocks(question: str, block_seconds: float = config.BLOCK_SECONDS) -> Iterator[Block]:
    words = question.split()
    n = len(words)
    for i, word in enumerate(words, start=1):
        yield Block(
            index=i,
            word=word,
            text=" ".join(words[:i]),
            t_emit=i * block_seconds,
            is_last=(i == n),
        )


def t_end(question: str, block_seconds: float = config.BLOCK_SECONDS) -> float:
    """Simulated time at which input ends (when the user stops 'speaking')."""
    return len(question.split()) * block_seconds


def stream_blocks_from_timings(
    words: list[WordTiming],
    duration: float,
    block_seconds: float = config.BLOCK_SECONDS,
) -> Iterator[Block]:
    """Emit 500 ms blocks along the real audio timeline (Path A).

    Block b (1-based) covers [0, b*block_seconds]; it exposes every word that has been
    *fully* spoken by then (word.end <= t), so words straddling a block boundary are
    excluded — matching the paper's partial-transcript construction. A block during a
    pause adds no new word and carries the unchanged cumulative text (the caller can
    treat that as NO_QUERY without re-deciding). `t_emit` is the block boundary; the
    final block's boundary may exceed `duration` (the audio ends mid-block).
    """
    n_blocks = max(1, math.ceil(duration / block_seconds))
    for b in range(1, n_blocks + 1):
        t = b * block_seconds
        spoken = [w for w in words if w.end <= t]
        new = [w for w in words if t - block_seconds < w.end <= t]
        yield Block(
            index=b,
            word=" ".join(w.word for w in new),
            text=" ".join(w.word for w in spoken),
            t_emit=t,
            is_last=(b == n_blocks),
        )
