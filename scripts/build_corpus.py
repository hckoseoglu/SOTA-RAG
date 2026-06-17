"""Build the pooled-snippet BM25 corpus cache from the raw CRAG dump.

Usage: python scripts/build_corpus.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from streamrag import config
from streamrag.corpus import build_corpus


def main() -> None:
    if not config.CRAG_RAW.exists():
        raise SystemExit(f"raw CRAG file not found: {config.CRAG_RAW}")
    n = build_corpus(config.CRAG_RAW, config.SNIPPET_CORPUS)
    print(f"wrote {n} pooled snippet docs -> {config.SNIPPET_CORPUS}")


if __name__ == "__main__":
    main()
