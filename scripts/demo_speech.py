"""Walk the full speech pipeline for a few eval items, human-readable (Path A, §13).

For each item it shows the whole flow end to end so you can *observe* the mechanism:
  1. question -> synthesized audio (Piper TTS) + transcription/word-timings (faster-whisper)
  2. split into 500 ms blocks along the real spoken timeline (pauses marked)
  3. live streaming: per-block trigger decision (NO_QUERY vs a new query) + the commit
  4. retrieval for the committed query (top BM25 pages)
  5. the answer
  6. latency accounting (first-token, paper model): streaming vs open_book + % saving

Needs the audio cache (scripts/build_audio.py) + ANTHROPIC_API_KEY (live trigger/answer).

Usage:
  python scripts/demo_speech.py             # first 2 eval items
  python scripts/demo_speech.py --n 3       # first 3
  python scripts/demo_speech.py a91df871    # specific item id prefix(es)
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from streamrag import config
from streamrag.audio import load_audio_timings
from streamrag.corpus import WebCorpus
from streamrag.llm import LLM
from streamrag.pipeline import Pipeline
from streamrag.response import Responder
from streamrag.streaming import stream_blocks_from_timings
from streamrag.tools import WebTool
from streamrag.trigger import WebTrigger

BS = config.BLOCK_SECONDS


def hr(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def show_audio(aq) -> None:
    print(f"  audio   : {aq.wav}  ({aq.duration:.2f}s)   listen: afplay {config.AUDIO_DIR}/{aq.wav}")
    if aq.asr_text:
        print(f"  whisper heard : {aq.asr_text!r}   [timing: {aq.timing}]")
    print(f"  word timings ({len(aq.words)} words):")
    for w in aq.words:
        bar_at = int(w.start / BS)  # which 500ms block this word starts in
        print(f"    {w.start:5.2f}-{w.end:5.2f}s  (blk {bar_at + 1})  {w.word}")


def show_blocks(aq) -> None:
    blocks = list(stream_blocks_from_timings(aq.words, aq.duration))
    flat = len(aq.question.split())
    print(f"  {len(blocks)} blocks on the real timeline (t_end={aq.duration:.2f}s)  "
          f"vs {flat} flat one-word blocks (t_end={flat * BS:.1f}s).")
    print("  (pause/unchanged blocks add no new word -> auto NO_QUERY, skipped by the trigger)")
    for b in blocks:
        entry = f"+[{b.word}]" if b.word else "+[ -- pause -- ]"
        print(f"    blk{b.index:2d} @{b.t_emit:4.1f}s  {entry:24}| {b.text}")


async def run_item(pipeline: Pipeline, corpus: WebCorpus, item: dict, aq) -> None:
    hr(f"ITEM {item['id'][:8]}   [{item.get('case_label', '?')}]   domain={item.get('domain')}")
    print(f"  question: {item['question']}")
    print(f"  gold    : {item['gold_answer']}     query_time: {item['query_time']}")

    print("\n--- 1) TEXT -> SPEECH (Piper) + TRANSCRIPTION/ALIGNMENT (faster-whisper) ---")
    show_audio(aq)

    print("\n--- 2) SPLIT INTO 500 ms BLOCKS (real spoken timeline) ---")
    show_blocks(aq)

    print("\n--- 3) STREAMING: per-block trigger decision (live) ---")
    r = await pipeline.run(item, "streaming")
    for d in r.trace:
        mark = "   <<< COMMIT (fires tool, cancels any prior)" if r.commit_block == d.index else ""
        print(f"    blk{d.index:2d} | {d.decision}{mark}")
    if r.cancelled_queries:
        print(f"    superseded/cancelled queries: {r.cancelled_queries}")
    print(f"    => committed at block {r.commit_block} (t={r.commit_time:.2f}s of {r.t_end:.2f}s) "
          f"query={r.committed_query!r}")

    print("\n--- 4) RETRIEVAL for the committed query (top-5 pooled BM25 pages) ---")
    for i, h in enumerate(corpus.search(r.committed_query or "", 5), 1):
        print(f"    [{i}] {h.doc.page_name[:68]:68}  (bm25 {h.score:.1f})")

    print("\n--- 5) ANSWER (from full question + retrieved results) ---")
    print(f"    {r.prediction}")

    print("\n--- 6) LATENCY (first-token, paper model) ---")
    print(f"    streaming : {r.user_latency:.2f}s   (overlap {r.overlap_seconds:.2f}s before input ended)")
    print(f"    open_book : {r.open_book_latency:.2f}s   (waits the full tool latency after input)")
    print(f"    saving    : {r.open_book_latency - r.user_latency:+.2f}s "
          f"= {r.pct_savings:.1f}% of the 3.37s tool-use latency")
    print(f"    threads   : {r.max_threads}   (single-thread invariant: must be 1)")


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ids", nargs="*", help="item id prefixes (default: first --n items)")
    ap.add_argument("--n", type=int, default=2, help="how many items if no ids given")
    args = ap.parse_args()

    timings = load_audio_timings()
    if not timings:
        sys.exit(f"no audio timings at {config.AUDIO_TIMINGS} — run scripts/build_audio.py first")

    items = [json.loads(l) for l in open(config.EVAL_SET, encoding="utf-8")]
    if args.ids:
        items = [it for it in items if any(it["id"].startswith(p) for p in args.ids)]
    else:
        items = items[: args.n]
    if not items:
        sys.exit("no matching eval items")

    print("loading corpus...", file=sys.stderr)
    corpus = WebCorpus.load(config.SNIPPET_CORPUS)
    llm = LLM()
    pipeline = Pipeline(WebTool(corpus), WebTrigger(llm), Responder(llm), audio_timings=timings)

    for it in items:
        aq = timings.get(it["id"])
        if aq is None:
            print(f"(no audio for {it['id'][:8]} — skipping)")
            continue
        await run_item(pipeline, corpus, it, aq)


if __name__ == "__main__":
    asyncio.run(main())
