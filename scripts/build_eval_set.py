"""Curate a web-answerable eval subset from CRAG (CLAUDE.md §7).

We are web-only for v1, so we deliberately EXCLUDE finance/sports real-time &
fast-changing rows (those need the live KG/API). We deliberately INCLUDE both:
  - early-commit cases: static/simple, entity stated early; and
  - late-disambiguation cases: comparisons ("A or B", B last) and trailing-year
    questions where an answer-determining token arrives late.
Each item is labeled so trigger behavior is interpretable.

Usage: python scripts/build_eval_set.py [N_per_bucket]
"""
import bz2
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from streamrag import config

WEB_DOMAINS = {"open", "movie", "music"}  # avoid finance/sports (live KG) for v1
_TRAILING_YEAR = re.compile(r"(19|20)\d{2}\s*\??$")
_MONTHS = ("january february march april may june july august september october "
           "november december").split()


def is_late_disambiguation(r: dict) -> bool:
    q = r["query"].strip().lower().rstrip("?").strip()
    if r["question_type"] == "comparison" and (" or " in q):
        return True
    if _TRAILING_YEAR.search(r["query"].strip()):
        return True
    last_words = q.split()[-3:]
    return any(m in last_words for m in _MONTHS)


def is_early_commit(r: dict) -> bool:
    return (
        r["question_type"] == "simple"
        and r["static_or_dynamic"] == "static"
        and not is_late_disambiguation(r)
    )


def main() -> None:
    per_bucket = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    buckets: dict[str, list[dict]] = {"early_commit": [], "late_disambiguation": [], "false_premise": []}

    with bz2.open(config.CRAG_RAW, "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["domain"] not in WEB_DOMAINS:
                continue
            label = None
            if r["question_type"] == "false_premise":
                label = "false_premise"
            elif is_late_disambiguation(r):
                label = "late_disambiguation"
            elif is_early_commit(r):
                label = "early_commit"
            if label and len(buckets[label]) < per_bucket:
                buckets[label].append({
                    "id": r["interaction_id"],
                    "question": r["query"],
                    "query_time": r["query_time"],
                    "gold_answer": r["answer"],
                    "alt_ans": r.get("alt_ans", []),
                    "domain": r["domain"],
                    "question_type": r["question_type"],
                    "static_or_dynamic": r["static_or_dynamic"],
                    "case_label": label,
                })
            if all(len(v) >= per_bucket for v in buckets.values()):
                break

    items = [it for v in buckets.values() for it in v]
    config.EVAL_SET.parent.mkdir(parents=True, exist_ok=True)
    with open(config.EVAL_SET, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"wrote {len(items)} items -> {config.EVAL_SET}")
    for k, v in buckets.items():
        print(f"  {k}: {len(v)}")


if __name__ == "__main__":
    main()
