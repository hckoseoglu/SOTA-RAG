from streamrag.streaming import stream_blocks, t_end


def test_block_emission_cumulative_prefixes():
    blocks = list(stream_blocks("alpha beta gamma", block_seconds=0.5))
    assert [b.text for b in blocks] == ["alpha", "alpha beta", "alpha beta gamma"]
    assert [b.word for b in blocks] == ["alpha", "beta", "gamma"]
    assert [b.index for b in blocks] == [1, 2, 3]


def test_emission_times_and_last_flag():
    blocks = list(stream_blocks("a b c", block_seconds=0.5))
    assert [b.t_emit for b in blocks] == [0.5, 1.0, 1.5]
    assert [b.is_last for b in blocks] == [False, False, True]


def test_t_end_matches_word_count():
    assert t_end("a b c", 0.5) == 1.5
    assert t_end("longest known length of a tiger shark in meters", 0.5) == 4.5
