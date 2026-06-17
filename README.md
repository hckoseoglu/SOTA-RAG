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
  streaming.py       # block-wise partial-input simulator (1 word ≈ one 500 ms block)
  trigger.py         # per-block query-gen decision + NO_QUERY parsing (prompted LLM)
  response.py        # answer generation (H.1 / H.2)
  judge.py           # LLM-as-judge (Appendix I)
  pipeline.py        # run one query in a mode; latency accounting on a simulated clock
  metrics.py         # pure latency-math functions
  prompts/*.txt      # H.1–H.6 + judge, transcribed from the paper appendix
scripts/             # build_corpus, build_eval_set, run_eval, compare, web_retrieval_demo
tests/               # deterministic unit tests
```

## Models
Per-block trigger uses **Haiku 4.5** (cheap, called many times); answer + judge use
**Sonnet 4.6**. All set in `src/streamrag/config.py`.
