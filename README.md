# Streaming RAG — Model-Triggered (English text PoC)

A proof of concept of **Model-Triggered Streaming RAG** from *"Stream RAG: Instant and
Accurate Spoken Dialogue Systems with Streaming Tool Usage"* (arXiv:2510.02044).

It demonstrates the mechanism and the **latency win**: the system issues retrieval
queries *during* a user's partial input, commits early when nothing new is being said
(`NO_QUERY`), and cancels superseded queries so only **one** tool call runs at a time —
cutting user-perceived latency without losing accuracy versus waiting for the full input.

See `CLAUDE.md` for the full scope, deliberate simplifications, and design notes.

## Modes
- `closed_book` — answer from model knowledge only (no tool). Prompt H.1.
- `open_book` — issue the query only **after** input ends; pay full tool latency. Prompts H.5 (web query) + H.2 (answer). The latency baseline.
- `streaming` — the Model-Triggered loop: per ~500 ms block decide `NO_QUERY` vs a new query, cancel-on-new-query, commit early, answer at end. Prompts H.6 (web query) + H.2 (answer).

## End-to-end flow
Per eval item, `pipeline.run(item, mode)` does:
1. **Stream the input** in ~500 ms blocks. Text mode = one word per block; **speech mode
   (Path A)** = blocks follow the *real* spoken timeline (audio + per-word timings), where
   block *b* exposes every word fully spoken by `b × 500 ms` (straddling words + pauses
   handled naturally).
2. **Trigger per block** (streaming): a prompted LLM (Haiku, H.6) sees the partial text +
   the previous query and returns `NO_QUERY` (nothing new) or a new query.
3. **Single tool thread**: a new query cancels any in-flight call — only one runs at a time
   (no reflector). The committed query's retrieval overlaps the still-incoming input.
4. **Retrieve**: pooled-snippet BM25 over ~13.5k CRAG page snippets → top-k distinct pages.
5. **Answer** (H.2, Sonnet) from the full question + retrieved results.
6. **Judge** (Appendix I, Sonnet, structured output) scores +1/0/−1; **latency** is computed
   on a simulated clock (first-token model, paper Table 3).

`open_book` skips steps 2–3 (one query after input ends, full tool latency); `closed_book`
skips retrieval entirely.

## Retrieval (web-only v1)
Web search is **pooled-snippet BM25**: all ~13.5k CRAG page snippets (title + snippet)
are indexed into one corpus, and the generated query retrieves the top-k distinct pages
across the whole pool. This is deliberate — a wrong/early query can fetch genuinely wrong
documents, which makes the paper's **lock-in** failure mode observable. The KG tool is a
stub for the documented upgrade path. (BGE reranker / full-HTML chunking is the upgrade.)

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put your real ANTHROPIC_API_KEY in .env
```

### Get the data (CRAG)
Download the CRAG Task 1&2 dev file (~705 MB) into `data/crag_raw/`, then build the pooled corpus:
```bash
# data/crag_raw/crag_task_1_and_2_dev_v4.jsonl.bz2  (from github.com/facebookresearch/CRAG)
python scripts/build_corpus.py        # -> data/crag_raw/snippet_corpus.jsonl
python scripts/build_eval_set.py 6    # -> data/eval_set.jsonl (web-answerable, labeled)
```

## Run the evaluation
```bash
python scripts/run_eval.py results.jsonl   # runs all 3 modes + judge (needs ANTHROPIC_API_KEY)
python scripts/compare.py results.jsonl    # per-mode accuracy + P50/P90 latency + % savings + threads
```

## Speech input (Path A)
Make the streaming *input* speech-realistic — no GPU (CLAUDE.md §13). Each question is
rendered to audio and the 500 ms blocks fire on the **real spoken timeline** (variable
pacing + pauses); the trigger still gets clean partial text, so only the *timing* changes.
Build the audio cache once, then watch full runs:
```bash
pip install -r requirements-audio.txt
python -m piper.download_voices en_US-lessac-medium
mkdir -p data/audio/voices && mv en_US-lessac-medium.onnx* data/audio/voices/
python scripts/build_audio.py                      # -> data/audio/{*.wav, timings.jsonl}
python scripts/demo_speech.py a91df871 37d00a45    # observe the full flow on 2 items
```
`run_eval.py` uses the audio timeline automatically once `data/audio/timings.jsonl` exists
(toggle via `config.USE_AUDIO_TIMELINE`). The heavy TTS (Piper) / ASR (faster-whisper) libs
live **only** in `build_audio.py`; the runtime just reads the cache. Both install on Python
3.14 (onnxruntime/ctranslate2, no torch). Next (Path B): swap the brain for a real speech
model (Qwen-Omni) on cloud — its native audio encoder replaces faster-whisper.

## Tests
```bash
python -m pytest -q   # deterministic units: metrics, thread_manager, streaming, tools, trigger parsing
```

## Layout
```
src/streamrag/
  config.py          # models, latency constants, paths (swap models here)
  llm.py             # thin async Anthropic wrapper
  corpus.py          # pooled-snippet BM25 web corpus (WebTool backend)
  tools.py           # Tool interface, WebTool (async, cancellable), KGTool stub
  thread_manager.py  # single-thread cancel-on-new-query manager
  streaming.py       # block-wise input simulator (flat word timeline OR real audio timeline)
  audio.py           # speech-input data (per-word timings); reads the build_audio cache
  trigger.py         # per-block query-gen decision + NO_QUERY parsing (prompted LLM)
  response.py        # answer generation (H.1 / H.2)
  judge.py           # LLM-as-judge (Appendix I, structured output)
  pipeline.py        # run one query in a mode; latency accounting on a simulated clock
  metrics.py         # pure latency-math functions (first-token model)
  prompts/*.txt      # H.1–H.6 + judge, transcribed from the paper appendix
scripts/             # build_corpus, build_eval_set, run_eval, compare, web_retrieval_demo,
                     # build_audio (TTS+align), demo_speech (observe the full flow)
tests/               # deterministic unit tests
```

## Models
Per-block trigger uses **Haiku 4.5** (cheap, called many times); answer + judge use
**Sonnet 4.6**. All set in `src/streamrag/config.py`.
