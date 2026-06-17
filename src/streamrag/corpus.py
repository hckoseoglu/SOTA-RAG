"""Pooled-snippet BM25 web corpus (the WebTool backend).

All ~13.5k page snippets across every CRAG item are pooled into one BM25 index.
A generated query retrieves the top-k *distinct* pages across the whole pool, so a
wrong/early query can fetch genuinely wrong documents — which is what makes the
lock-in failure mode (paper §3.2.2) observable. BM25 is purely lexical (keyword)
and deterministic; a dense BGE reranker is the documented upgrade path.

Indexed unit per page = `page_name + ". " + page_snippet` (title + CRAG editorial
snippet), NOT the full HTML.
"""
from __future__ import annotations

import bz2
import dataclasses
import html
import json
import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@dataclass
class Doc:
    doc_id: str
    interaction_id: str
    domain: str
    page_name: str
    page_url: str
    text: str  # title + snippet, used both for ranking and as the reference shown to the answer model


@dataclass
class Hit:
    doc: Doc
    score: float


def build_corpus(raw_path: str | Path, out_path: str | Path) -> int:
    """Extract every page snippet across all CRAG items into one pooled JSONL."""
    n_docs = 0
    with bz2.open(raw_path, "rt") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            r = json.loads(line)
            for i, p in enumerate(r.get("search_results") or []):
                name = (p.get("page_name") or "").strip()
                snippet = html.unescape((p.get("page_snippet") or "").strip())
                if not name and not snippet:
                    continue
                rec = {
                    "doc_id": f"{r['interaction_id']}#{i}",
                    "interaction_id": r["interaction_id"],
                    "domain": r["domain"],
                    "page_name": name,
                    "page_url": p.get("page_url", ""),
                    "text": (html.unescape(name) + ". " + snippet).strip(),
                }
                fout.write(json.dumps(rec) + "\n")
                n_docs += 1
    return n_docs


class WebCorpus:
    """Loaded pooled corpus + BM25 index."""

    def __init__(self, docs: list[Doc]) -> None:
        self.docs = docs
        self._bm25 = BM25Okapi([tokenize(d.text) for d in docs])

    @classmethod
    def load(cls, path: str | Path) -> "WebCorpus":
        fields = {f.name for f in dataclasses.fields(Doc)}
        docs: list[Doc] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                docs.append(Doc(**{k: v for k, v in r.items() if k in fields}))
        return cls(docs)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        """Top-k *distinct* pages (deduped by url then page_name) for the query."""
        if not query.strip():
            return []
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(self.docs)), key=lambda i: scores[i], reverse=True)
        hits: list[Hit] = []
        seen: set[str] = set()
        for i in order:
            if scores[i] <= 0:
                break
            doc = self.docs[i]
            key = doc.page_url or doc.page_name
            if key in seen:
                continue
            seen.add(key)
            hits.append(Hit(doc=doc, score=float(scores[i])))
            if len(hits) >= k:
                break
        return hits
