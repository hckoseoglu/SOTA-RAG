"""Block-wise partial-input simulator (CLAUDE.md §2, §3).

Streaming is simulated by revealing the question one word at a time; each word is
one ~500 ms block. Block b exposes the cumulative prefix Q_1:b with emission time
b * BLOCK_SECONDS on the simulated clock.

Upgrade path: replace the word source with ASR partial transcripts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from . import config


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
