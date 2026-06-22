"""Audio-timeline block emission (Path A) — pure, deterministic, no audio needed."""
from streamrag.audio import WordTiming, load_audio_timings
from streamrag.streaming import stream_blocks_from_timings


def _words():
    # "a" 0.0-0.3 | "big" 0.4-0.9 (straddles 0.5) | <pause> | "cat" 1.6-1.9
    return [
        WordTiming("a", 0.0, 0.3),
        WordTiming("big", 0.4, 0.9),
        WordTiming("cat", 1.6, 1.9),
    ]


def test_block_count_and_t_end():
    blocks = list(stream_blocks_from_timings(_words(), duration=1.9, block_seconds=0.5))
    assert [b.index for b in blocks] == [1, 2, 3, 4]   # ceil(1.9 / 0.5) = 4
    assert blocks[-1].is_last and not blocks[0].is_last
    assert blocks[-1].t_emit == 2.0                    # final boundary can exceed duration


def test_straddling_word_excluded_until_fully_spoken():
    blocks = list(stream_blocks_from_timings(_words(), duration=1.9, block_seconds=0.5))
    # block 1 covers [0,0.5]: only "a" is fully spoken ("big" ends at 0.9, straddles)
    assert blocks[0].text == "a"
    # block 2 covers [0,1.0]: "big" now complete
    assert blocks[1].text == "a big"


def test_pause_block_carries_unchanged_text():
    blocks = list(stream_blocks_from_timings(_words(), duration=1.9, block_seconds=0.5))
    # block 3 covers [0,1.5]: "cat" (ends 1.9) not spoken yet -> no new word, text unchanged
    assert blocks[2].word == ""
    assert blocks[2].text == "a big"
    # block 4 covers [0,2.0]: "cat" complete
    assert blocks[3].text == "a big cat"
    assert blocks[3].word == "cat"


def test_short_audio_yields_at_least_one_block():
    blocks = list(stream_blocks_from_timings([WordTiming("hi", 0.0, 0.2)], duration=0.2))
    assert len(blocks) == 1
    assert blocks[0].text == "hi" and blocks[0].is_last


def test_load_audio_timings_missing_file_is_empty():
    assert load_audio_timings("/nonexistent/timings.jsonl") == {}
