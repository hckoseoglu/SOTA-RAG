"""LLM-as-judge implementing the Appendix I rubric (CLAUDE.md §7).

Three-way scoring: +1 correct / 0 missing-or-unsure / -1 wrong. The paper's judge
prompt only emits score in {0, 1}; a prediction that explicitly declines ("I don't
know" / "I'm not sure") is mapped to 0 (missing), everything else scored 1 or -1.
Accuracy reported elsewhere = fraction scored +1.

The score is read via structured outputs (Anthropic constrained decoding), exactly
as the trigger does (see trigger.py): the rubric prompt text is kept verbatim, but
the *output* is forced to `{explanation, score}` so parsing can never fail and
silently mis-score a correct answer. `explanation` precedes `score` in the schema so
the model states its reasoning before committing to the number.
"""
from __future__ import annotations

import json
import re

from . import config, prompts
from .llm import LLMClient

# Appendix-I rubric emits a JSON blob with an "explanation" and a "score" in {0, 1}.
_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "explanation": {
            "type": "string",
            "description": "Short explanation of the judgment (one sentence).",
        },
        "score": {
            "type": "integer",
            "enum": [0, 1],
            "description": "1 if the prediction matches the ground truth, else 0.",
        },
    },
    "required": ["explanation", "score"],
    "additionalProperties": False,
}

_MISSING_MARKERS = (
    "i don't know",
    "i dont know",
    "i'm not sure",
    "im not sure",
    "not sure",
    "cannot determine",
    "can't determine",
    "unable to determine",
)


def _looks_missing(prediction: str) -> bool:
    p = prediction.strip().lower()
    return any(m in p for m in _MISSING_MARKERS)


def _extract_score(raw: str) -> int:
    """Pull the 0/1 score out of the judge's structured-output JSON.

    Structured outputs guarantee valid JSON, so json.loads is the primary path
    (and robust against the word "score" appearing inside the explanation text).
    The regex is a tolerant fallback for non-JSON outputs (e.g. a fake LLM in tests).
    """
    try:
        return int(json.loads(raw)["score"])
    except Exception:
        m = re.search(r'"?score"?\s*[:=]\s*"?(-?\d)"?', raw)
        return int(m.group(1)) if m else 0


class Judge:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    async def score(self, question: str, gold_answer: str, prediction: str) -> int:
        """Return three-way score: +1 correct, 0 missing/unsure, -1 wrong."""
        if _looks_missing(prediction):
            return 0
        prompt = prompts.fill(
            "judge", question=question, gold_answer=gold_answer, prediction=prediction
        )
        raw = await self.llm.complete(
            model=config.JUDGE_MODEL,
            prompt=prompt,
            temperature=config.JUDGE_TEMPERATURE,
            max_tokens=config.JUDGE_MAX_TOKENS,
            output_schema=_JUDGE_SCHEMA,  # constrained decoding -> clean {explanation, score}
        )
        binary = _extract_score(raw)  # paper's rubric emits 0 or 1
        if binary == 1:
            return 1
        return -1  # not correct and not flagged missing -> wrong
