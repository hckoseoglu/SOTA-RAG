"""Run all three modes over the eval set, judge each answer, write results.jsonl.

Requires ANTHROPIC_API_KEY (live LLM calls for trigger/answer/judge).
Usage: python scripts/run_eval.py [results.jsonl]
"""
import asyncio
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from streamrag import config
from streamrag.audio import load_audio_timings
from streamrag.corpus import WebCorpus
from streamrag.judge import Judge
from streamrag.llm import LLM
from streamrag.pipeline import Mode, Pipeline
from streamrag.response import Responder
from streamrag.tools import WebTool
from streamrag.trigger import WebTrigger

# EVAL_MODES / EVAL_LIMIT let a Path-B run stay small (Qwen-on-T4 is slow over the tunnel).
MODES: list[Mode] = os.environ.get("EVAL_MODES", "closed_book,open_book,streaming").split(",")


def load_eval_set() -> list[dict]:
    with open(config.EVAL_SET, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


async def main() -> None:
    out_path = sys.argv[1] if len(sys.argv) > 1 else "results.jsonl"
    items = load_eval_set()
    limit = int(os.environ.get("EVAL_LIMIT", "0"))
    if limit:
        items = items[:limit]
    print(f"loaded {len(items)} eval items; modes={MODES}; loading corpus...", file=sys.stderr)
    corpus = WebCorpus.load(config.SNIPPET_CORPUS)

    audio_timings = load_audio_timings() if config.USE_AUDIO_TIMELINE else {}
    mode_note = (
        f"audio timeline ({len(audio_timings)} items)" if audio_timings else "flat word timeline"
    )
    print(f"streaming input: {mode_note}", file=sys.stderr)

    llm = LLM()
    # Trigger backend: prompted Claude (default) or Qwen-Omni served on Colab (Path B).
    if config.TRIGGER_BACKEND == "qwen":
        from streamrag.qwen_omni import QwenOmniClient, QwenWebTrigger
        trigger = QwenWebTrigger(QwenOmniClient())
        print(f"trigger backend: Qwen-Omni @ {config.QWEN_OMNI_URL}", file=sys.stderr)
    else:
        trigger = WebTrigger(llm)
        print("trigger backend: Claude (prompted)", file=sys.stderr)

    pipeline = Pipeline(WebTool(corpus), trigger, Responder(llm), audio_timings=audio_timings)
    judge = Judge(llm)

    rows: list[dict] = []
    for item in items:
        for mode in MODES:
            res = await pipeline.run(item, mode)
            score = await judge.score(item["question"], item["gold_answer"], res.prediction)
            row = asdict(res)
            row["score"] = score
            row["gold_answer"] = item["gold_answer"]
            row["case_label"] = item.get("case_label")
            row["domain"] = item.get("domain")
            rows.append(row)
            print(f"[{mode:11}] {item['id'][:8]} score={score:+d} "
                  f"lat={res.user_latency:.2f}s threads={res.max_threads} :: {res.prediction[:60]}",
                  file=sys.stderr)

    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} rows -> {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
