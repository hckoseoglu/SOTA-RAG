from streamrag import metrics

# Paper Table 3 P50 (Qwen2.5-7B, AudioCRAG-Synthetic).
L = 3.37        # tool-use latency = Query Gen (0.59) + Tool Results Gen (2.78)
RG = 2.52       # speech Response Gen (first token)
CB_RG = 1.34    # Closed Book Response Gen (no tool refs to process)


def test_overlap_seconds():
    assert metrics.commit_overlap_seconds(3.5, 4.5, L) == 1.0   # min(L, gap)
    assert metrics.commit_overlap_seconds(4.5, 4.5, L) == 0.0   # commit at t_end
    assert metrics.commit_overlap_seconds(0.0, 100.0, L) == L   # capped at tool latency


def test_open_book_reproduces_paper_first_token():
    # Table 3: Open Book P50 = 0.59 + 2.78 + 2.52 = 5.89 ≈ 5.90 (rounding in the paper).
    assert abs(metrics.open_book_first_token(L, RG) - 5.89) < 1e-9


def test_open_book_pays_endpoint_when_enabled():
    assert abs(metrics.open_book_first_token(L, RG, endpoint_latency=0.7) - (5.89 + 0.7)) < 1e-9


def test_streaming_floor_is_response_gen():
    # Commit early enough that the whole tool call overlaps input -> only Response Gen left.
    lat = metrics.streaming_first_token(commit_time=0.5, t_end=10.0, tool_latency=L, response_gen=RG)
    assert abs(lat - RG) < 1e-9


def test_streaming_partial_overlap_is_remainder_plus_answer():
    # commit at 3.5, t_end 4.5: tool ready at 6.87 -> remainder 2.37, + Response Gen.
    lat = metrics.streaming_first_token(3.5, 4.5, L, RG)
    assert abs(lat - (2.37 + RG)) < 1e-9


def test_commit_on_last_block_equals_open_book_minus_vad():
    # No overlap (commit at t_end): streaming pays full tool latency + answer, but skips VAD.
    lat = metrics.streaming_first_token(4.5, 4.5, L, RG)
    assert abs(lat - (L + RG)) < 1e-9
    assert abs(lat - metrics.open_book_first_token(L, RG, endpoint_latency=0.0)) < 1e-9


def test_closed_book_first_token():
    assert metrics.closed_book_first_token(CB_RG) == CB_RG
    assert abs(metrics.closed_book_first_token(CB_RG, endpoint_latency=0.7) - (CB_RG + 0.7)) < 1e-9


def test_streaming_beats_open_book_on_early_commit():
    stream = metrics.streaming_first_token(3.5, 4.5, L, RG)
    open_book = metrics.open_book_first_token(L, RG)
    assert metrics.savings_vs_open_book(stream, open_book) > 0
    assert metrics.pct_tool_latency_savings(stream, open_book, L) > 0


def test_pct_savings_framings():
    # Tool-use-latency framing (paper Table 1 headline): saved / 3.37.
    assert abs(metrics.pct_tool_latency_savings(5.32, 5.89, L) - 100.0 * 0.57 / L) < 1e-9
    assert metrics.pct_tool_latency_savings(4.0, 4.0, 0.0) == 0.0
    # First-token framing (paper §5.3): saved / open-book first token.
    assert abs(metrics.pct_first_token_savings(5.32, 5.90) - 100.0 * 0.58 / 5.90) < 1e-9
    assert metrics.pct_first_token_savings(4.0, 0.0) == 0.0


def test_percentile():
    assert metrics.percentile([1, 2, 3, 4], 50) == 2.5
    assert metrics.percentile([5], 90) == 5
    assert metrics.percentile([], 50) == 0.0
