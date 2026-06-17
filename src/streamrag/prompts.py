"""Load prompt templates from prompts/*.txt (CLAUDE.md §8: no inlined prompts).

Each template is transcribed verbatim from the paper's appendix; the citation
is recorded in APPENDIX below. The H.3/H.5/H.6/H.4 templates additionally carry
a "### Query / ### Query Time / Previous Result" injection block following the
H.1/H.2 style, since the appendix shows the instruction text but not the literal
input slots.

`fill` uses targeted placeholder replacement (not str.format) so the JSON braces
inside the KG prompts don't get mangled.
"""
from __future__ import annotations

from .config import PROMPTS_DIR

# Citations into the paper (arXiv:2510.02044).
APPENDIX = {
    "closed_book": "H.1",
    "open_book_answer": "H.2",
    "kg_open": "H.3",
    "kg_stream": "H.4",
    "web_open": "H.5",
    "web_stream": "H.6",
    "judge": "Appendix I",
}


def load(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")


def fill(name: str, **kwargs: object) -> str:
    text = load(name)
    for key, value in kwargs.items():
        text = text.replace("{" + key + "}", str(value))
    return text
