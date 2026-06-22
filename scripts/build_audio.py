"""Render the eval questions to speech + recover per-word timings (Path A, §13).

One-time preprocessing (like build_corpus.py). For each eval item it:
  1. synthesizes the question to a WAV with Piper TTS,
  2. recovers per-word start/end times by aligning with faster-whisper,
  3. maps the *clean* question tokens onto those real timings,
and writes everything to `data/audio/timings.jsonl` (+ the WAVs, kept for the later
Qwen-Omni audio-in upgrade). The heavy libs (piper-tts, faster-whisper) are imported
ONLY here; the runtime package reads the JSONL cache via streamrag.audio.

Requires: pip install -r requirements-audio.txt, and a Piper voice at config.PIPER_VOICE
(download once: python -m piper.download_voices en_US-lessac-medium  --then move the
.onnx[.json] into data/audio/voices/).

Usage: python scripts/build_audio.py
"""
import json
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from streamrag import config


def _synthesize(voice, text: str, wav_path: Path) -> float:
    """TTS `text` to `wav_path`; return audio duration in seconds."""
    with wave.open(str(wav_path), "wb") as wf:
        voice.synthesize_wav(text, wf)
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def _word_times(model, wav_path: Path) -> list[tuple[str, float, float]]:
    """Align: return [(word, start, end), ...] from faster-whisper word timestamps."""
    segments, _ = model.transcribe(
        str(wav_path), word_timestamps=True, language="en", beam_size=1
    )
    out: list[tuple[str, float, float]] = []
    for seg in segments:
        for w in seg.words or []:
            out.append((w.word.strip(), float(w.start), float(w.end)))
    return out


def _map_clean_tokens(
    question: str, asr_words: list[tuple[str, float, float]], duration: float
) -> tuple[list[dict], bool]:
    """Attach real timings to the CLEAN question tokens.

    When the ASR word count matches the question token count (the common case for
    clean TTS) we zip directly. Otherwise we fall back to distributing the clean
    tokens evenly across the real audio duration — the total timeline stays real,
    only the per-word split is approximate. Returns (words, used_fallback).
    """
    tokens = question.split()
    if len(asr_words) == len(tokens) and tokens:
        words = [
            {"w": tokens[i], "start": asr_words[i][1], "end": asr_words[i][2]}
            for i in range(len(tokens))
        ]
        return words, False
    n = max(1, len(tokens))
    step = duration / n
    words = [
        {"w": tokens[i], "start": round(i * step, 3), "end": round((i + 1) * step, 3)}
        for i in range(len(tokens))
    ]
    return words, True


def main() -> None:
    from faster_whisper import WhisperModel
    from piper import PiperVoice

    if not config.PIPER_VOICE.exists():
        sys.exit(
            f"Piper voice not found at {config.PIPER_VOICE}.\n"
            "Run: python -m piper.download_voices en_US-lessac-medium\n"
            f"then move en_US-lessac-medium.onnx[.json] into {config.PIPER_VOICE.parent}/"
        )

    config.AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    items = [json.loads(l) for l in open(config.EVAL_SET, encoding="utf-8")]
    print(f"rendering {len(items)} questions -> {config.AUDIO_DIR}", file=sys.stderr)

    voice = PiperVoice.load(str(config.PIPER_VOICE))
    model = WhisperModel(config.WHISPER_MODEL, device="cpu", compute_type="int8")

    rows: list[dict] = []
    fallbacks = 0
    for item in items:
        iid, question = item["id"], item["question"]
        wav_path = config.AUDIO_DIR / f"{iid}.wav"
        duration = _synthesize(voice, question, wav_path)
        asr = _word_times(model, wav_path)
        words, used_fallback = _map_clean_tokens(question, asr, duration)
        fallbacks += int(used_fallback)
        rows.append({
            "id": iid,
            "question": question,
            "audio_duration": round(duration, 3),
            "wav": wav_path.name,
            "asr_text": " ".join(w[0] for w in asr),   # raw transcript (observability)
            "timing": "even_split" if used_fallback else "aligned",
            "words": words,
        })
        flag = " [even-split fallback]" if used_fallback else ""
        print(f"  {iid[:8]} dur={duration:5.2f}s words={len(words):2d}{flag} :: {question[:48]}",
              file=sys.stderr)

    with open(config.AUDIO_TIMINGS, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    avg = sum(r["audio_duration"] for r in rows) / max(1, len(rows))
    print(f"wrote {len(rows)} rows -> {config.AUDIO_TIMINGS} "
          f"(avg {avg:.2f}s/question; {fallbacks} even-split fallback(s))")


if __name__ == "__main__":
    main()
