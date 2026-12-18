"""Graders turn (model output, test case) into a score between 0 and 1.

Three families, from cheapest to most flexible:
  * deterministic string checks (exact_match, contains, regex)
  * numeric checks (numeric)
  * model-graded (llm_judge) - another Claude call scores against a rubric
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from . import model as model_mod


@dataclass
class Grade:
    score: float  # 0.0 - 1.0
    passed: bool
    reason: str = ""
    extra: dict = field(default_factory=dict)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower()).rstrip(".")


def exact_match(output: str, case: dict) -> Grade:
    ok = _norm(output) == _norm(case["expected"])
    return Grade(float(ok), ok, f"expected {case['expected']!r}")


def contains(output: str, case: dict) -> Grade:
    needles = case["expected"] if isinstance(case["expected"], list) else [case["expected"]]
    hits = [n for n in needles if _norm(n) in _norm(output)]
    score = len(hits) / len(needles)
    return Grade(score, score == 1.0, f"found {len(hits)}/{len(needles)}: {hits}")


def regex(output: str, case: dict) -> Grade:
    ok = re.search(case["pattern"], output, re.IGNORECASE | re.DOTALL) is not None
    return Grade(float(ok), ok, f"pattern {case['pattern']!r}")


def numeric(output: str, case: dict) -> Grade:
    """Pass if the LAST number in the output is within `tolerance` of `expected`."""
    nums = re.findall(r"-?\d[\d,]*\.?\d*", output)
    if not nums:
        return Grade(0.0, False, "no number found")
    got = float(nums[-1].replace(",", "").rstrip("."))
    tol = case.get("tolerance", 1e-6)
    ok = abs(got - float(case["expected"])) <= tol
    return Grade(float(ok), ok, f"got {got}, expected {case['expected']}")


JUDGE_SYSTEM = """You are a strict, fair evaluator. Grade the RESPONSE against the RUBRIC.
Score each rubric criterion independently, then give an overall score from 1 to 5:
5 = fully meets every criterion, 3 = partially meets, 1 = fails.
Reason before scoring. Do not reward length or style that the rubric does not ask for."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "score": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
    },
    "required": ["reasoning", "score"],
    "additionalProperties": False,
}


def llm_judge(output: str, case: dict, *, judge_model: str = model_mod.DEFAULT_MODEL) -> Grade:
    prompt = (
        f"<task>\n{case['prompt']}\n</task>\n\n"
        f"<rubric>\n{case['rubric']}\n</rubric>\n\n"
        f"<response>\n{output}\n</response>"
    )
    c = model_mod.complete(
        prompt,
        system=JUDGE_SYSTEM,
        model=judge_model,
        output_schema=JUDGE_SCHEMA,
    )
    if c.stop_reason == "refusal":
        return Grade(0.0, False, "judge refused")
    verdict = json.loads(c.text)
    score = (verdict["score"] - 1) / 4  # map 1..5 -> 0..1
    threshold = case.get("pass_score", 4)
    return Grade(score, verdict["score"] >= threshold, verdict["reasoning"], {"raw_score": verdict["score"]})


GRADERS = {
    "exact_match": exact_match,
    "contains": contains,
    "regex": regex,
    "numeric": numeric,
    "llm_judge": llm_judge,
}
