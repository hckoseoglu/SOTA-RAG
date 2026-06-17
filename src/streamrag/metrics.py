"""Latency accounting — pure functions on a simulated clock (CLAUDE.md §6).

We report **first-token latency**: the time from end-of-input (when the user stops
"speaking") to the first token of the spoken answer. It decomposes as

    first_token = Query Gen + Tool Results Gen + Response Gen           (paper Table 3)

where Query Gen + Tool Results Gen is the injected "tool use latency" (3.37s) and
Response Gen is the (speech) answer synthesis, which always runs *after* input and
is never overlappable. All math is computed from logged simulated timestamps + the
injected latencies — never from real wall-clock sleeps — so it is reproducible.

For `streaming`, the committed query's tool call may start before t_end, so only the
*remainder* of the tool-use latency is paid after input. Streaming also skips the
endpoint-detection wait that open/closed book pay (Table 3, footnote 1): the query
was already fired mid-utterance, so there is no need to wait for the turn to end
before starting work. That endpoint term (config.ENDPOINT_LATENCY) is the inherent
"wait for trailing silence" cost (paid even by a model with native turn detection)
and defaults to 0.0 to reproduce the paper's AudioCRAG-Synthetic numbers exactly.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass


def commit_overlap_seconds(commit_time: float, t_end: float, tool_latency: float) -> float:
    """How many seconds of the committed tool call overlapped the still-incoming input."""
    if commit_time >= t_end:
        return 0.0
    return min(tool_latency, t_end - commit_time)


def open_book_first_token(
    tool_latency: float, response_gen: float, endpoint_latency: float = 0.0
) -> float:
    """Open book pays the full pipeline after input ends: it must wait for the
    endpoint, then generate the query, run the tool, and synthesize the answer.
    With endpoint=0 and the Table-3 P50 constants this is 3.37 + 2.52 = 5.89 ≈ 5.90."""
    return endpoint_latency + tool_latency + response_gen


def streaming_first_token(
    commit_time: float, t_end: float, tool_latency: float, response_gen: float
) -> float:
    """Post-input wait for the streaming mode.

    The committed query's tool call is ready at commit_time + tool_latency; if that
    is at/before t_end the results are already in hand and the only post-input cost
    is Response Gen. Streaming skips the endpoint wait entirely. The floor is
    Response Gen (the answer can never be produced before input ends); committing on
    the final block yields tool_latency + response_gen, i.e. the open-book cost
    minus VAD.
    """
    tool_remainder = max(0.0, (commit_time + tool_latency) - t_end)
    return tool_remainder + response_gen


def closed_book_first_token(closed_response_gen: float, endpoint_latency: float = 0.0) -> float:
    """No tool, no query — just wait for the endpoint, then answer from model
    knowledge. Closed-book answer synthesis is faster (no tool references to process)."""
    return endpoint_latency + closed_response_gen


def savings_vs_open_book(streaming_latency: float, open_book_latency: float) -> float:
    return open_book_latency - streaming_latency


def pct_tool_latency_savings(
    streaming_latency: float, open_book_latency: float, tool_latency: float
) -> float:
    """Latency savings as a percentage of tool-use latency — the paper's Table-1
    "% Savings" definition (denominator = 3.37s). Synthetic headline = 20.7%."""
    if tool_latency <= 0:
        return 0.0
    return 100.0 * (open_book_latency - streaming_latency) / tool_latency


def pct_first_token_savings(streaming_latency: float, open_book_latency: float) -> float:
    """Savings as a percentage of open-book first-token latency — the paper's §5.3
    framing (5.90 -> 5.32 = 9.8%)."""
    if open_book_latency <= 0:
        return 0.0
    return 100.0 * (open_book_latency - streaming_latency) / open_book_latency


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile (p in [0, 100]). Empty -> 0.0."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    rank = (p / 100.0) * (len(xs) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(xs) - 1)
    frac = rank - lo
    return xs[lo] + (xs[hi] - xs[lo]) * frac


@dataclass
class LatencySummary:
    mode: str
    n: int
    p50_latency: float
    p90_latency: float
    mean_latency: float
    mean_pct_savings: float       # of tool-use latency (paper Table 1)
    avg_threads: float

    def as_row(self) -> dict:
        return {
            "mode": self.mode,
            "n": self.n,
            "p50_first_token_s": round(self.p50_latency, 3),
            "p90_first_token_s": round(self.p90_latency, 3),
            "mean_first_token_s": round(self.mean_latency, 3),
            "mean_pct_tool_savings": round(self.mean_pct_savings, 1),
            "avg_threads": round(self.avg_threads, 2),
        }


def summarize(
    mode: str,
    latencies: list[float],
    pct_savings_list: list[float],
    thread_counts: list[int],
) -> LatencySummary:
    return LatencySummary(
        mode=mode,
        n=len(latencies),
        p50_latency=percentile(latencies, 50),
        p90_latency=percentile(latencies, 90),
        mean_latency=statistics.fmean(latencies) if latencies else 0.0,
        mean_pct_savings=statistics.fmean(pct_savings_list) if pct_savings_list else 0.0,
        avg_threads=statistics.fmean(thread_counts) if thread_counts else 0.0,
    )
