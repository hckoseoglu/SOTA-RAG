"""Prototype: pooled-snippet BM25 web retrieval over the CRAG corpus.

Purpose: show concretely what the WebTool will return for a generated query,
and demonstrate the lock-in contrast (full query vs early/locked-in query).
This is a throwaway demo to validate the approach before building src/streamrag/tools.py.
"""
import bz2
import html
import json
import os
import re
import sys

from rank_bm25 import BM25Okapi

RAW = "data/crag_raw/crag_task_1_and_2_dev_v4.jsonl.bz2"
CORPUS = "data/crag_raw/snippet_corpus.jsonl"

_TOK = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOK.findall(text.lower())


def build_corpus() -> None:
    """Extract every page snippet across all CRAG items into one pooled corpus file."""
    n_items = n_docs = 0
    with bz2.open(RAW, "rt") as fin, open(CORPUS, "w") as fout:
        for line in fin:
            r = json.loads(line)
            n_items += 1
            for i, p in enumerate(r.get("search_results") or []):
                name = (p.get("page_name") or "").strip()
                snip = html.unescape((p.get("page_snippet") or "").strip())
                if not name and not snip:
                    continue
                rec = {
                    "doc_id": f"{r['interaction_id']}#{i}",
                    "interaction_id": r["interaction_id"],
                    "domain": r["domain"],
                    "src_query": r["query"],
                    "gold_answer": r["answer"],
                    "page_name": name,
                    "page_url": p.get("page_url", ""),
                    "text": html.unescape(name) + ". " + snip,
                }
                fout.write(json.dumps(rec) + "\n")
                n_docs += 1
    print(f"built corpus: {n_items} items -> {n_docs} snippet docs", file=sys.stderr)


def load_corpus() -> list[dict]:
    with open(CORPUS) as f:
        return [json.loads(line) for line in f]


def find_item(docs: list[dict], needle: str) -> dict | None:
    for d in docs:
        if needle.lower() in d["src_query"].lower():
            return d
    return None


def show(label: str, query: str, bm25, docs, gold_iid: str, k: int = 5) -> None:
    scores = bm25.get_scores(tokenize(query))
    order = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:k]
    print(f"\n{'='*78}\n{label}\n  query: {query!r}")
    if gold_iid:
        ranks = [rank for rank, i in enumerate(order, 1) if docs[i]['interaction_id'] == gold_iid]
        print(f"  gold item's pages in top-{k}: {ranks or 'NONE'}")
    print(f"  {'-'*74}")
    for rank, i in enumerate(order, 1):
        d = docs[i]
        mark = "  <-- GOLD ITEM" if d["interaction_id"] == gold_iid else ""
        snip = d["text"].replace("\n", " ")
        print(f"  #{rank} [{scores[i]:5.1f}] ({d['domain']}) {d['page_name'][:62]}{mark}")
        print(f"        {snip[:150]}")


def main() -> None:
    if not os.path.exists(CORPUS):
        build_corpus()
    docs = load_corpus()
    print(f"corpus: {len(docs)} pooled snippet docs", file=sys.stderr)
    bm25 = BM25Okapi([tokenize(d["text"]) for d in docs])

    shark = find_item(docs, "longest known length of a tiger shark")
    calvin = find_item(docs, "calvin harris or the chainsmokers")

    if shark:
        print(f"\n### CASE A (early-commit)  gold='{shark['gold_answer']}'  iid={shark['interaction_id']}")
        show("A1 full/committed query", "longest tiger shark length meters", bm25, docs, shark["interaction_id"])
        show("A2 early partial query", "longest known length", bm25, docs, shark["interaction_id"])

    if calvin:
        print(f"\n\n### CASE B (lock-in risk)  gold='{calvin['gold_answer']}'  iid={calvin['interaction_id']}")
        show("B1 full query (both entities)",
             "calvin harris vs the chainsmokers number one hits billboard dance electronic",
             bm25, docs, calvin["interaction_id"])
        show("B2 LOCKED-IN query (only first entity)",
             "calvin harris number one hits",
             bm25, docs, calvin["interaction_id"])


if __name__ == "__main__":
    main()
