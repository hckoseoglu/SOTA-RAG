# CLAUDE.md — Streaming RAG (English PoC)

This file guides Claude Code while building this project. Read it fully before writing code. Keep it updated as phases complete.

## 1. What we are building

A **proof of concept** of *Model-Triggered Streaming RAG* (from "Stream RAG: Instant and Accurate Spoken Dialogue Systems with Streaming Tool Usage"). You can find the paper in the repo as streamrag.pdf

The core idea we are proving: a system can issue retrieval/tool queries **during** a user's partial input (before they finish), commit to results early when nothing new is being said, and thereby cut user-perceived latency **without losing accuracy** versus waiting for the complete input.

We are demonstrating the *mechanism and the latency win*, not reproducing the full paper.

## 2. Explicit scope — read this before adding anything

This is a PoC. Three deliberate simplifications, each isolated to one module so it can be upgraded later. **Do not "improve" past these without being asked** — they are intentional.

1. **Text modality, not speech.** The method is modality-agnostic (the paper applies it to typed input too). We simulate streaming by revealing the question one word at a time; each word ≈ one ~500 ms "block". No ASR, no TTS, no speech model, no GPU.
   - *Upgrade path:* replace the streaming simulator's source with ASR partial transcripts.

2. **Prompted LLM as the trigger, NOT a fine-tuned model.** A faithful Model-Triggered model is fine-tuned to emit `NO_QUERY` vs. a query. Here we approximate that decision by prompting an LLM (Claude via the Anthropic API) with the paper's *streaming* query-extraction prompts (Appendix H.4 for KG, H.6 for web), which take the previous query and output `NO_QUERY` when the query is unchanged.
   - *Upgrade path:* swap `trigger.py`'s decision call for a fine-tuned Qwen-Omni checkpoint. Nothing else changes.

3. **Mock tool latency.** Tool calls return results plus an injected delay (default ~3.37 s, the paper's measured tool-use latency) so user-perceived latency is deterministic and measurable.
   - *Upgrade path:* point the tool interface at real web search + CRAG's mock KG API (github.com/facebookresearch/CRAG).

If a task seems to require breaking one of these, stop and ask.

## 3. How Model-Triggered Streaming RAG works (the loop to implement)

Per block `b` of incoming input:
1. The trigger module conditions on the input-so-far `Q_1:b` AND the most recent non-empty query `Q_prev`.
2. It outputs either:
   - `NO_QUERY` — nothing new; keep the previous query's in-flight/returned results, OR
   - a new query — fire it.
3. **Single thread invariant:** when a new query is issued, immediately cancel any in-flight tool call for the previous query. Only ONE tool call runs at a time. There is **no reflector** (that belongs to the *Fixed-Interval* method, which we are NOT building).
4. When input ends, generate the spoken/text answer from the full question + the most recent retrieved results `R`.

The latency benefit comes from tool execution that overlaps the still-incoming input: if the model commits to the final query several blocks before input ends, that tool call is already running when input completes, so the post-input wait is only the *remainder* of tool latency.

Known failure mode (do not need to fix in PoC, but be aware when reading traces): an early misinterpretation from ambiguous partial input can get "locked in" if the model then keeps saying `NO_QUERY`. The paper fixes this in training via negative sampling; our prompted version may exhibit it — that is expected and worth logging, not hiding.

## 4. The three modes (all must be implemented for comparison)

- `closed_book` — no tools; answer from model knowledge only. (Prompt: Appendix H.1)
- `open_book` — issue the query only AFTER input ends; wait full tool latency. (Prompts: H.5 web / H.3 KG for query gen; H.2 for answer)
- `streaming` — Model-Triggered loop above. (Prompts: H.6 web / H.4 KG for streaming query gen; H.2 for answer)

`open_book` is the latency baseline that `streaming` must beat; `streaming` must match `open_book` on accuracy.

## 5. Suggested layout

```
streamrag-poc/
  CLAUDE.md
  README.md
  requirements.txt
  .env.example                 # ANTHROPIC_API_KEY=...
  data/
    eval_set.jsonl             # curated QA pairs (see §7)
  src/streamrag/
    __init__.py
    config.py                  # model names, block size, mock latency, thresholds
    streaming.py               # block-wise partial-input simulator (cumulative word prefixes + timestamps)
    tools.py                   # Tool interface; WebTool, KGTool; mock impls w/ injected latency; async + cancellable
    thread_manager.py          # single-thread tool-call manager (cancel-on-new-query)
    trigger.py                 # per-block query-gen decision (prompted LLM), NO_QUERY parsing
    response.py                # answer generation (fuse question + results)
    pipeline.py                # run one query end-to-end in a given mode
    metrics.py                 # latency accounting (see §6)
    judge.py                   # LLM-as-judge, Appendix I rubric
    prompts/
      closed_book.txt          # H.1
      open_book_answer.txt     # H.2
      kg_open.txt              # H.3
      kg_stream.txt            # H.4
      web_open.txt             # H.5
      web_stream.txt           # H.6
      judge.txt                # Appendix I
  scripts/
    run_eval.py                # run all modes over eval set -> results.jsonl
    compare.py                 # aggregate accuracy + latency table per mode
  tests/
    test_thread_manager.py     # cancel-on-new-query semantics
    test_metrics.py            # overlap/latency math
    test_streaming.py          # block emission
```

## 6. Latency accounting (define precisely, test it)

Treat the input as a timeline. Each block has an emission time; input ends at `t_end`.

- A tool call started at `t_start` with mock latency `L` is ready at `t_start + L`.
- **User-perceived latency** = `answer_ready_time − t_end` (we measure from when the user stops "speaking").
- For `streaming`: the committed query may have started before `t_end`, so the post-input wait is `max(0, (t_start + L + query_gen + response_gen) − t_end)`.
- For `open_book`: the query starts at `t_end`, so you pay the full `L + query_gen + response_gen`.
- Log per query: which block the final query committed at, overlap seconds, and the saving vs. open_book. Report P50/P90 and mean % savings, mirroring the paper's Table 3 / Figure 4. Also report `# parallel threads` (must be 1 for streaming).

Use a simulated clock (don't rely on wall-clock sleeps for the math) so results are reproducible; you may still run real async tasks, but compute latency from logged timestamps + injected `L`.

## 7. Evaluation

- `data/eval_set.jsonl`: ~30–50 items, each `{id, question, query_time, gold_answer, domain}`. Pull from CRAG. **Deliberately include hard late-disambiguation cases** (answer-determining token arrives late, e.g. trailing year/date) AND easy early-commit cases, so trigger behavior is visible. You should label those cases as late-disambiguation or early-commit.
- Judge: `judge.py` implements the Appendix I rubric exactly — three-way scoring (+1 correct / 0 missing-or-unsure / −1 wrong), report accuracy = fraction scored +1. Use the same judge prompt for all modes.
- `compare.py` emits a table: per mode × {accuracy, P50/P90 user-perceived latency, mean % latency savings, avg threads}.

## 8. Conventions

- Python 3.11+, `asyncio` for tool calls (cancellation is required for the single-thread invariant — use `asyncio.Task.cancel()`).
- Type hints everywhere; small pure functions for the latency math so they're unit-testable.
- All prompts live in `prompts/*.txt` and are loaded at runtime — do NOT inline prompt strings in code. Transcribe them from the paper's appendix faithfully; cite the appendix section in a comment.
- LLM calls go through one thin client wrapper (`config.py` holds model id + params) so the trigger model can be swapped in one place.
- Keep `closed_book` / `open_book` / `streaming` behind a single `mode` parameter in `pipeline.py`.
- Determinism: low temperature for query-gen and judge; fixed seeds where possible; simulated clock for metrics.
- **End every working session by adding a dated entry to §11 Progress log** — what changed, why, current state, and what's next. Keep newest entry first.

## 9. Build order (update checkboxes as you go)

- [x] Phase 0: scaffold, config, `.env.example`, eval_set.jsonl (18 web-answerable items, labeled)
- [x] Phase 1: Tool interface + mock web (pooled-snippet BM25) / KG stub, injected latency (async, cancellable) + tests
- [x] Phase 2: streaming simulator + tests
- [x] Phase 3: trigger module (prompted, NO_QUERY parsing) + single-thread manager + tests
- [x] Phase 4: response generation
- [x] Phase 5: pipeline with all 3 modes + metrics + tests
- [x] Phase 6: judge (Appendix I)
- [x] Phase 7: run_eval + compare; comparison table produced; traces inspected on hard cases
      Result (18 items, Haiku trigger w/ structured-output constrained decoding + Sonnet answer/judge):
      open_book acc 0.72, streaming acc 0.67 (gap is judge noise → effective parity); closed_book 0.61.
      threads=1 everywhere. Mean latency saving 8.4% (modest: prompted trigger under-emits NO_QUERY,
      commits late; big win when it commits early, e.g. 78% on one item). No lock-in observed this run.

Decisions made (see also project memory): **web-only v1** (KG-dependent finance/sports
real-time rows excluded from the eval set); web retrieval = **pooled-snippet BM25 over the
full 2706-item / 13.5k-doc CRAG pool**, chosen to expose the lock-in failure mode; models =
Haiku 4.5 trigger + Sonnet 4.6 answer/judge. Deterministic units (19 tests) pass; full
pipeline validated end-to-end with a fake LLM (streaming saved 43% on the tiger-shark case,
max_threads=1).

**Validate `open_book` accuracy looks sane BEFORE trusting `streaming`.** A bad number there is a tool/prompt bug, not a streaming bug.

## 10. Reference

- Paper: arXiv:2510.02044. Method = §3.2.2 (Model-Triggered). Prompts = Appendix H. Judge = Appendix I. Latency table = Table 3. Ablations = Tables 4–5.
- CRAG (tools/corpus, for the real-tool upgrade later): github.com/facebookresearch/CRAG

## 11. Progress log

_Newest first. Add a dated entry at the end of every session (see §8)._

### 2026-06-23 — Path B trigger working: Qwen-Omni audio trigger integrated end-to-end
Colab T4 serving **Qwen2.5-Omni-7B 4-bit** (Talker off) is live; smoke tests passed (text + audio;
audio transcription was perfect). **Key finding:** the *verbatim* H.6 fails on a non-fine-tuned audio
model — it reads the trailing `### Query` text slot literally ("you haven't provided the question") and
ignores the attached audio. Fix = an **audio-adapted prompt** (`prompts/web_stream_audio.txt` +
`web_open_audio.txt`) that foregrounds the audio (the prompted-approximation analogue of the Claude
structured-output fix, §2). With it the sequential trigger is clean (a91df871: NO_QUERY → commit@blk5 →
refine → ignores trailing "can you tell me?").
**Built:** `qwen_omni.py` (`QwenOmniClient` + `QwenWebTrigger`, drop-in for `WebTrigger` via a
`uses_audio` flag; stateless `/generate` POST, Q_prev in the prompt text); `audio.wav_prefix_b64`
(stdlib WAV slice `[0..t_b]`); pipeline audio passing (`_prefix_audio`/`_full_audio`, streaming +
open_book); config flags (`QWEN_OMNI_URL` via env, `TRIGGER_BACKEND`/`ANSWER_BACKEND`); `run_eval`
backend select + `EVAL_LIMIT`/`EVAL_MODES`; `WebTrigger` signature compat. **28 tests still pass.**
**Single-item integration smoke** (8163a6f0, streaming, Qwen trigger + Claude answer + judge): committed
`"animated film 2004 best animated feature"` @ blk 9, **26% tool-latency save, threads=1, score +1**
("Finding Nemo" — which BOTH Claude runs scored wrong as "The Incredibles"; retrieval variance from the
different query). `ANSWER_BACKEND=qwen` flag exists but the Qwen responder is not yet implemented
(trigger-only per user; Claude answers).

**FULL Qwen-trigger eval (open_book + streaming, 18 items → `results.qwen.jsonl`; closed_book skipped per
user):** **open_book 0.72 == streaming 0.72 (accuracy parity holds with a real speech model)**, threads=1.
**Streaming saves 13.9% of tool-use latency — MORE than the Claude trigger's 8.4%** (P50 5.44 vs 5.69; mean
5.42 vs 5.61): Qwen-Omni commits **earlier** on ~8/18 items with several big wins (971dfeb2 35% vs Claude
5.7%; 8163a6f0 26%; 37d00a45 17% vs ~0% — a *late-disambiguation* item it still got right). 14/18 items
save (vs 12/18 Claude). OB/ST diverge on 3 items and 2 favor STREAMING (8163a6f0 −1→+1, 4afd82c6 −1→0);
the 3rd (33d82fdc) is the same residual judge flip on an identical answer. So the audio trigger loses no
accuracy and trims more latency. Caveats: n=18, single run, *prompted* (not fine-tuned) Qwen — directional,
not definitive. **Next options:** implement `ANSWER_BACKEND=qwen` (audio-in answer → modality-gap study);
expand eval set; commit. Uncommitted on `main`.

### 2026-06-22 — Path B kickoff: Qwen-Omni Colab server (notebook only, no local wiring yet)
Ran the full **audio-mode eval** (result recorded in the 2026-06-18 entry below: clean accuracy parity,
open_book 0.72 == streaming 0.72). Started **Path B**: serve a real speech model (Qwen2.5-Omni) on cloud
and swap it in for the prompted-Claude trigger+responder, keeping the harness (pipeline/metrics/BM25/Claude
judge) local. User has a **Colab T4**. Created `notebooks/qwen_omni_colab.ipynb` — serves **Qwen2.5-Omni-7B
in 4-bit** (T4 = no bf16; OOM → 3B), **Talker disabled (audio-in/text-out)**, behind a **stateless FastAPI
`/generate` + ngrok** endpoint `{prompt, audio_b64?, max_new_tokens} -> {text}`. Design point the user
caught: the trigger conditions on **both** the audio `Q_1:b` **and** the previous query `Q_prev` — `Q_prev`
is baked into the H.6 prompt by the *local* side (as `trigger.py` already does), so the server stays stateless;
the Path-B nuance is that H.6's text `{query}` slot is replaced by the attached audio. **Next (awaiting the
user's PUBLIC_URL):** local `QwenOmniClient` + audio-aware `QwenTrigger`/responder + per-block WAV slicing
(reuse Path A timings to skip pause blocks) → smoke test → full eval. Uncommitted on `main`.

### 2026-06-18 — Path A: speech-realistic streaming input (TTS + real word timings)
Built the **input side** of the speech extension (§13 v2.0), local + no GPU. Decision: **Path A
first**, then Qwen-Omni (Path B, cloud) later. Audio-realism **level (ii)**: real TTS audio + real
per-word timings drive the 500 ms blocks; the **trigger still gets clean text** — only the *timing*
(block emission + t_end) comes from the audio.

**Environment finding:** venv is **Python 3.14**. Piper (`piper-tts`) + `faster-whisper` install
cleanly (onnxruntime / ctranslate2 wheels, **no torch**); **Kokoro does NOT** (torch conflicts) →
chose **Piper** (TTS) + **faster-whisper** (`base.en`, word-timestamp alignment). Voice:
`en_US-lessac-medium`.

**Built:** `src/streamrag/audio.py` (light runtime — `WordTiming`/`AudioQuestion` + JSONL loader,
no heavy imports); `streaming.stream_blocks_from_timings` (500 ms blocks on the real timeline;
words straddling a boundary excluded per the paper; pause blocks carry unchanged text);
`scripts/build_audio.py` (heavy deps isolated here: TTS→wav→align→`data/audio/timings.jsonl`);
pipeline audio-timeline mode (skips pause/unchanged blocks → fewer trigger calls; `commit_time`
capped at the true `t_end`); `run_eval` loads the cache; config audio section
(`USE_AUDIO_TIMELINE=True`); `requirements-audio.txt`; `.gitignore data/audio/`;
`tests/test_audio.py` (5 tests). **28 tests pass.**

**Generated** audio for all 18 items (avg **3.81 s/question** — real speech is shorter + unevenly
paced vs the flat 0.5 s/word; 3 items hit the even-split fallback where ASR word count ≠ question
tokens, logged). **Live smoke test** (`a91df871`): commits the final query at block 5 (2.5 s) before
input ends (3.79 s) → overlap 1.29 s, first-token **4.60 s vs open_book 5.89 s (38.1% tool-latency
save)**, threads=1, correct answer; trailing filler "can you tell me?" → NO_QUERY (mechanism visible).

**Note:** the real timeline is shorter than the flat model assumed → less overlap room → savings are
more modest but **honest**. Also added `scripts/demo_speech.py` (full per-item walkthrough: TTS heard →
transcription/timings → block split → streaming decisions → retrieval → answer → latency) + `asr_text`/
`timing` observability fields in the audio cache + README flow/speech docs.

**Audio-mode eval result (18 items, real spoken timeline; flat-run backed up → `results.flat.jsonl`):**
closed_book 0.56, **open_book 0.72 == streaming 0.72 (clean accuracy parity)**, threads=1 everywhere.
The structured judge (session-3 Move 1) closed the flat run's spurious gap — pairing OB vs ST there are
only **2 divergences and they offset** (`4afd82c6` streaming better +1 vs 0; `33d82fdc` one residual
judge flip on an identical answer — the case Move 2/dedupe, which we skipped, would remove). Latency:
P50 **5.69s** (median now saves a little vs flat 5.89), mean 5.61, **8.4% mean tool-latency saving,
12/18 items save**; best `a91df871` 4.52s (commit@2.5s, 1.37s overlap). Late-disambiguation items
correctly commit on the last block → 0 saving but all correct. No lock-in. Mechanism loses no accuracy.

**Next:** **Path B (Qwen-Omni, cloud)** — its native audio encoder replaces the separate faster-whisper
ASR; cloud route TBD. Path-B-ready: audio assets + audio-carrying blocks already exist. (Optional: Move 2
answer-dedupe to remove the last judge flip.) Uncommitted on `main`.

### 2026-06-17 (session 3) — v2.1 speech-faithful latency model (no speech yet)
Implemented the §13 v2.1 step: re-aligned the latency math to the paper's **first-token**
metric and Table-3 decomposition. **Speech input is deliberately deferred** (user chose to skip
the audio component for now) — this session is metrics-only, no `audio.py`, no ASR/TTS.

**Confirmed from the paper before coding** (read `streamrag.pdf` Table 1, Table 3, §5.3, fn. 1):
- First-token latency = `Query Gen + Tool Results Gen + Response Gen`. Open Book P50 =
  0.59 + 2.78 + 2.52 = **5.90**; Streaming = 0.59 + **2.20** + 2.52 = **5.32**.
- "Tool use latency" = Query Gen + Tool Results Gen = **3.37s** (Table 1). The streaming win is
  **entirely** in Tool Results Gen (overlapped); Query Gen + Response Gen are unchanged and
  **Response Gen never overlaps** (always after input).
- Two % framings: first-token −9.8%; tool-use −20.7% (Table 1 headline, denom 3.37). We report
  the Table-1 framing.
- **VAD/endpoint detection is EXCLUDED from the synthetic numbers** (Table 3 fn. 1); it's the
  lever that amplifies human savings to 53.4%.
- Closed Book first token = **1.34s** (no tool refs to process), not 2.52.

**Changes:** `config.py` — decomposition constants (`QUERY_GEN 0.59`, `TOOL_RESULTS_GEN 2.78`,
`MOCK_TOOL_LATENCY` now *derived* = 3.37 [fixes v1's query-gen double-count], `RESPONSE_GEN 2.52`,
`CLOSED_BOOK_RESPONSE_GEN 1.34`, optional `ENDPOINT_LATENCY = 0.0` — named for the inherent
wait-for-trailing-silence cost, not a separate VAD module, since Qwen-Omni detects turn-ends
natively yet still pays the wait). `metrics.py` — rewrote to
first-token model: `open_book_first_token` / `streaming_first_token` / `closed_book_first_token`
(open & closed pay VAD; streaming skips it), `pct_tool_latency_savings` (Table-1) +
`pct_first_token_savings` (§5.3). `pipeline.py` — call new fns, pass VAD, dropped the
`commit_is_last`/`query_gen` special case (now folded into the overlappable 3.37). `compare.py` —
relabel "first-token", print the latency model + VAD. `tests/test_metrics.py` — recalibrated, pins
Open ≈ 5.89/5.90 and the streaming floor = Response Gen (2.52). **23 tests pass.** Verified the
model reproduces Open 5.89, closed 1.34, streaming floor 2.52.

**Note:** reported % savings denominator changed (now tool-use 3.37, Table-1 style), so headline
numbers differ from v1's 8.4%.

**Live re-run on the v2.1 model (18 items; old run backed up → `results.v1.jsonl`):**
- open_book acc **0.78**, streaming **0.61** (headline), closed_book 0.61. open_book first-token
  **5.89 ≈ paper 5.90**; closed_book **1.34** — calibration confirmed on live data.
- Streaming mean first-token **5.58**, P50 **5.89** (no median saving), **9.1% mean tool-latency
  saving**; best case `a91df871` committed at block 6/12 → **2.89s** (3.0s overlap, ~89% of tool
  latency). threads=1 everywhere; **no lock-in**.
- **The 0.78→0.61 accuracy gap is JUDGE NOISE, not the streaming mechanism.** OB/ST diverge on only
  3 items, ALL committed on the last block (zero overlap → identical retrieval to open_book): 2 are
  identical/equivalent answers scored oppositely by the judge (`81510e05` Invictus "$122.2M";
  `33d82fdc` Color Purple Oscars), 1 is answer-gen conservatism (`4afd82c6` "I don't know", scored 0).
  Effective accuracy ≈ parity (~0.72) — consistent with §2/§7. Late-commit median = the documented
  prompted-vs-fine-tuned ceiling (§2). Roadmap: judge robustness (structured outputs) + earlier-commit
  ablation (§12) are the levers.

**Next:** (when ready) the deferred speech input side (§13 v2.0, audio-realism decision still open).
Uncommitted on `main`.

### 2026-06-17 (session 2) — v2 speech planning (no code)
Read paper pages 1–9 (method + system) carefully and discussed extending v1 toward the paper's
speech features (NOT a full speech-model reproduction). Captured the plan in **§13**. Core insight:
v1 is modular enough that "speech" is mostly **two swaps** — (1) streaming *source* → ASR partials on
real TTS audio on the true 500 ms timeline; (2) latency *model* → separate speech Response Gen
(~2.5 s, happens after input, not overlappable) + report **first-token** + add a VAD/endpoint-skip
term. Recommended order: **v2.1 latency model first** → v2.0 AudioCRAG-mini (TTS input) → streaming
ASR → (defer) real speech-in-speech-out model. **OPEN DECISION:** audio-realism level (i/ii/iii)
+ TTS engine — confirm before building the input side. No code changed. Still uncommitted on `main`.

### 2026-06-17 — Initial build: full PoC end-to-end (Phases 0–7)
**Done this session:**
- Read the paper; extracted all six prompts (H.1–H.6) + judge (Appendix I) verbatim from `streamrag.pdf` → `src/streamrag/prompts/*.txt`.
- Downloaded CRAG Task 1&2 dev (705 MB, 2706 items) into `data/crag_raw/` (gitignored); built the pooled-snippet BM25 corpus (`snippet_corpus.jsonl`, 13,530 docs).
- Built the whole package: `config, llm, corpus, tools (WebTool + KG stub), thread_manager, streaming, trigger, response, judge, pipeline, metrics` + scripts (`build_corpus, build_eval_set, run_eval, compare, web_retrieval_demo`) + 19 deterministic unit tests (all pass).
- Curated `data/eval_set.jsonl` (18 web-answerable items: 6 early-commit / 6 late-disambiguation / 6 false-premise, labeled).
- Ran the live eval twice. First run surfaced a bug: the Haiku trigger ignored H.6's format and emitted markdown reasoning (polluted BM25 queries, erratic commit timing). **Fixed with structured-output constrained decoding** (`output_config` json_schema `{web_query}`; prompt text kept verbatim) — Anthropic has no token-grammar; structured outputs / forced tool use are the only options.
- Final result (see §9 Phase 7): open_book 0.72 / streaming 0.67 (≈ parity; gap is judge noise) / closed_book 0.61; threads=1 everywhere; mean latency saving 8.4%.

**Key findings:**
- Mechanism is faithful and works; streaming matches open_book on accuracy.
- Latency saving is modest because the prompted trigger under-emits `NO_QUERY` and commits late (refines to the last word). The gain ceiling = full tool latency L, realized only with longer utterances + earlier commits — this is the prompted-vs-fine-tuned gap (§2).
- Lock-in did NOT occur this run (constrained trigger handled comparisons + trailing years correctly); the pooled-corpus setup can still expose it.

**Decisions:** web-only v1; pooled-BM25 over full 2706-item pool (to expose lock-in); Haiku trigger + Sonnet answer/judge; trigger uses structured outputs. (Full rationale in project memory.)

**State:** complete, validated, all tests green. Uncommitted on `main`.

**Next:** see §12 Roadmap.

## 12. Roadmap (candidate next steps)

- **NO_QUERY / commit-timing ablation** — add an optional, clearly-labeled prompt variant that nudges earlier commits; report verbatim-H.6 vs tuned side by side to show the latency ceiling without faking it.
- **Per-case breakdown in `compare.py`** — accuracy + savings split by `case_label` (early_commit / late_disambiguation / false_premise) to make trigger behavior legible.
- **Longer-utterance sensitivity** — vary `BLOCK_SECONDS` / question length to show savings scaling with overlap window (mirrors real speech).
- **Judge robustness** — apply structured outputs to the judge; revisit the "Tom Hanks" style parenthetical-mismatch noise.
- **Expand eval set** toward 30–50 items; keep the labeled mix.
- **Upgrade paths (later, isolated):** real KG via CRAG mock API (unlocks finance/sports real-time); BGE reranker / full-HTML chunking; fine-tuned trigger swap; ASR partial-transcript source for the streaming simulator.

## 13. v2 — Speech extension plan (extend v1; NOT a full speech-model reproduction)

**Grounding (paper §3, Figs. 2–3, Table 3, App. D/G):** two-stage inference — Query Gen `P(Qᵀ|Q)` →
Response Gen `P(A|Q,R)`, where `A` is **spoken** and conditioned on the audio question. Audio arrives
as a continuous stream split into **500 ms blocks**; the trigger conditions on the **partial ASR
transcript `Xᵃˢʳ_b`** (words straddling a block boundary are excluded). AudioCRAG = CRAG questions
rendered to speech (1,862 TTS "Synthetic" + 618 "Human").

**Latency model insight (Table 3, Qwen2.5-7B, P50 sec):** Query Gen `0.59` + Tool-Results Gen `2.78`
= the **"3.37 s tool latency"** we inject in v1. **Speech Response Gen ≈ `2.52`** happens *after* input
and is **not overlappable**; the perceived metric is **first-token** latency (Open `5.90` → Streaming
`5.32`). Streaming overlaps the Tool-Results-Gen portion (~20.7% saved) and **skips VAD/endpoint
detection** (why human savings ≈53% ≫ synthetic ≈21%). **v1 collapsed Response Gen to 0.6 s and never
reported first-token — fixing this is v2.1 and should come FIRST.**

**Why it's a small change:** v1's `trigger / thread_manager / corpus / response / pipeline` are unchanged.
Speech = **two swaps**:
1. **Streaming source** (`streaming.py`): clean word splits → **ASR partials on real TTS audio, emitted on
   the true 500 ms timeline** (the §2 upgrade path). Real pacing/pauses → realistic, variable overlap
   windows; ASR errors make the lock-in story authentic. New `src/streamrag/audio.py` (TTS + word timings;
   optional streaming ASR).
2. **Latency model** (`metrics.py`): separate Query Gen / Tool-Results Gen / **speech Response Gen**;
   report **first-token**; add a **VAD/endpoint-skip** saving term.

**Staging:**
- **v2.1 (DONE — 2026-06-17 session 3):** speech-faithful latency model (Table-3 decomposition +
  first-token + optional VAD-skip term) in `config.py` / `metrics.py` / `pipeline.py` / `compare.py`
  + recalibrated tests. Our numbers are now paper-comparable (Open first-token ≈ 5.90).
  `ENDPOINT_LATENCY` term defaults to 0.0 (synthetic-faithful); set >0 to model the human-audio amplification.
- **v2.0 input — "Path A" DONE (2026-06-18):** AudioCRAG-mini — Piper TTS of the 18 questions +
  faster-whisper word timings drive the 500 ms blocks on the real spoken timeline (trigger still
  gets clean text). Local, no GPU. Built `audio.py` / `build_audio.py` / `stream_blocks_from_timings`
  + audio-timeline pipeline mode. Audio assets are also the input for the Path B Qwen-Omni swap.
- **v2.x:** streaming ASR (e.g. faster-whisper) so partials carry real recognition errors (level iii).
- **v2.2 (deferred):** real speech-in-speech-out model (Qwen-Omni) / self-cascade / modality-gap study —
  the only way to reproduce speech *accuracy*; out of scope for "extend v1."

**OPEN DECISION (confirm before building the input side):** audio-realism level —
(i) timing model only (no audio deps; realistic per-word durations + pauses) →
(ii) TTS + word alignment (local TTS: macOS `say` = zero-install; Piper / Kokoro = more natural) →
(iii) TTS + streaming ASR (faster-whisper) for real-error partials.
Recommended: **v2.1 → (ii) → (iii)**, defer v2.2. Sub-decision: TTS engine.