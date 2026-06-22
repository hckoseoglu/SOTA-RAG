"""Speech-input data: per-word timings recovered from synthesized audio (Path A).

This is the *runtime* half of the speech-input extension (CLAUDE.md §13). It is
deliberately dependency-light — it only defines the timing data structures and reads
the cache built by `scripts/build_audio.py`. The heavy TTS (Piper) + alignment
(faster-whisper) libraries are imported only by that build script, never here, so the
main pipeline keeps running on a minimal install.

Cache format (`data/audio/timings.jsonl`), one JSON object per eval item:
    {"id", "question", "audio_duration", "wav", "words": [{"w", "start", "end"}, ...]}
`words` carry the *clean* question tokens with their real spoken start/end times; the
trigger reads the cumulative transcript, the timeline drives block emission + t_end.

Upgrade path (Path B): feed these same audio prefixes to a speech model (Qwen-Omni),
whose native audio encoder replaces the separate ASR — see CLAUDE.md §13.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import config


@dataclass(frozen=True)
class WordTiming:
    word: str       # the (clean) spoken token
    start: float    # seconds from start of audio
    end: float      # seconds from start of audio


@dataclass(frozen=True)
class AudioQuestion:
    id: str
    question: str
    duration: float            # total audio length (= t_end on the spoken timeline)
    words: list[WordTiming]
    wav: str | None = None     # path to the rendered audio, if kept
    asr_text: str | None = None  # raw faster-whisper transcript (for observability)
    timing: str = "aligned"    # "aligned" (per-word) | "even_split" (fallback, see build_audio)


def load_audio_timings(path: Path | str = config.AUDIO_TIMINGS) -> dict[str, AudioQuestion]:
    """Load the per-item timing cache. Returns {} if the cache file is absent."""
    p = Path(path)
    if not p.exists():
        return {}
    out: dict[str, AudioQuestion] = {}
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            words = [
                WordTiming(w["w"], float(w["start"]), float(w["end"]))
                for w in row["words"]
            ]
            out[row["id"]] = AudioQuestion(
                id=row["id"],
                question=row["question"],
                duration=float(row["audio_duration"]),
                words=words,
                wav=row.get("wav"),
                asr_text=row.get("asr_text"),
                timing=row.get("timing", "aligned"),
            )
    return out
