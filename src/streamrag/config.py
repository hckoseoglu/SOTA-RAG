"""Central config: model ids, latency constants, paths, thresholds.

Everything tunable lives here so the trigger model (and other knobs) can be
swapped in one place (CLAUDE.md §8).
"""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()  # best-effort: load ANTHROPIC_API_KEY from .env if present
except Exception:  # python-dotenv not installed yet
    pass

# ---- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CRAG_RAW = DATA / "crag_raw" / "crag_task_1_and_2_dev_v4.jsonl.bz2"
SNIPPET_CORPUS = DATA / "crag_raw" / "snippet_corpus.jsonl"
EVAL_SET = DATA / "eval_set.jsonl"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

# ---- Models (swap here only) -------------------------------------------------
# Per-block trigger is called many times -> cheap/fast Haiku.
# Answer + judge favor accuracy -> Sonnet. (Upgrade path: fine-tuned trigger.)
TRIGGER_MODEL = "claude-haiku-4-5-20251001"
ANSWER_MODEL = "claude-sonnet-4-6"
JUDGE_MODEL = "claude-sonnet-4-6"

# ---- Determinism -------------------------------------------------------------
TRIGGER_TEMPERATURE = 0.0
ANSWER_TEMPERATURE = 0.0
JUDGE_TEMPERATURE = 0.0
TRIGGER_MAX_TOKENS = 128
ANSWER_MAX_TOKENS = 256
JUDGE_MAX_TOKENS = 256

# ---- Streaming + latency accounting (seconds) — CLAUDE.md §6; paper Table 3 ---
# First-token latency = Query Gen + Tool Results Gen + (speech) Response Gen, all
# measured from end-of-input to the FIRST TOKEN of the spoken answer (paper Table 3,
# Qwen2.5-7B, AudioCRAG-Synthetic, P50). The streaming win comes from overlapping
# the tool call (Query Gen + Tool Results Gen) with still-incoming input; Response
# Gen always runs after input ends and is never overlappable.
BLOCK_SECONDS = 0.5            # one word ≈ one ~500 ms block

# Latency decomposition — Table 3 P50 (Qwen2.5-7B, AudioCRAG-Synthetic).
QUERY_GEN_LATENCY = 0.59          # Table 3: tool query generation
TOOL_RESULTS_GEN_LATENCY = 2.78   # Table 3: tool result generation (the web-page bottleneck)
# "Tool use latency" the paper injects + reports = Query Gen + Tool Results Gen.
# (Table 1 cites this as 3.37s.) This is the portion streaming overlaps with input.
MOCK_TOOL_LATENCY = QUERY_GEN_LATENCY + TOOL_RESULTS_GEN_LATENCY  # = 3.37s
RESPONSE_GEN_LATENCY = 2.52       # Table 3: speech response synthesis (first token)
# Closed Book has no tool references to process, so its first token is faster.
CLOSED_BOOK_RESPONSE_GEN_LATENCY = 1.34  # Table 1: Closed Book Qwen2.5-7B first token (Syn.)

# Endpoint-detection latency: the wait to confirm the user has *finished* speaking
# (vs. a mid-utterance pause) before committing to answer. This is the inherent
# "wait for trailing silence" cost, not a separate VAD module — an end-to-end model
# like Qwen-Omni detects turn-ends natively but still pays the wait. The paper's
# *synthetic* numbers EXCLUDE it (Table 3, footnote 1): open/closed book must wait
# for the endpoint before answering, whereas streaming already fired its query and
# skips the wait. Default 0.0 stays faithful to AudioCRAG-Synthetic (reproduces
# Open 5.90 / Streaming 5.32). Set >0 (~0.5–1.0s) to model the human-audio
# amplification behind the paper's 53.4% human savings (open/closed pay it; streaming skips).
ENDPOINT_LATENCY = 0.0

# Real async sleep performed by a tool = MOCK_TOOL_LATENCY * TOOL_TIME_SCALE.
# Keeps eval fast while leaving tasks genuinely in-flight (so cancel-on-new-query
# is exercised). The latency MATH never uses this real sleep — see metrics.py.
TOOL_TIME_SCALE = 0.05

# ---- Retrieval ---------------------------------------------------------------
TOP_K = 5

# ---- Speech input (Path A) — CLAUDE.md §13 -----------------------------------
# Path A makes the streaming *input* speech-realistic: each question is rendered to
# audio (Piper TTS) and per-word timings are recovered by alignment (faster-whisper),
# so the 500 ms blocks fire on the real spoken timeline (variable pacing + pauses)
# instead of a flat one-word-per-block. The trigger still receives clean partial
# text; only the *timing* (block emission + t_end) comes from the audio. The heavy
# TTS/ASR libs live ONLY in scripts/build_audio.py; the runtime just reads the cache.
AUDIO_DIR = DATA / "audio"
AUDIO_TIMINGS = AUDIO_DIR / "timings.jsonl"          # cached per-word timings (built once)
PIPER_VOICE = AUDIO_DIR / "voices" / "en_US-lessac-medium.onnx"
WHISPER_MODEL = "base.en"                            # faster-whisper alignment model
# When True (and a timings cache exists), the streaming pipeline drives blocks from
# the audio timeline. Falls back to the flat word timeline when timings are missing.
USE_AUDIO_TIMELINE = True

# ---- Path B: Qwen-Omni backend (real speech model served on Colab) — §13 ------
# The trigger (and, optionally later, the responder) can be swapped from prompted
# Claude to Qwen2.5-Omni served on Colab (notebooks/qwen_omni_colab.ipynb). The
# harness stays local; only the model is remote. The ngrok URL is ephemeral, so it
# comes from the environment (never committed). Qwen reads the partial-utterance
# AUDIO directly (its native encoder = ASR built in); Q_prev rides in the prompt text.
QWEN_OMNI_URL = os.environ.get("QWEN_OMNI_URL", "")
TRIGGER_BACKEND = os.environ.get("TRIGGER_BACKEND", "claude")  # "claude" | "qwen"
ANSWER_BACKEND = os.environ.get("ANSWER_BACKEND", "claude")    # "claude" | "qwen" (qwen answer = follow-up)
QWEN_MAX_TOKENS = 64
QWEN_TIMEOUT = 180.0
