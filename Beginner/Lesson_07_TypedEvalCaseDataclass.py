"""
Lesson 07 - Give each eval case a type with a dataclass

Scenario
--------
Same credit bureau support chatbot as Lessons 05 and 06. The cases
are stored in datasets/credit_report_v1.jsonl, one customer query
and its expected label per line.

Why
---
A plain dict accepts any key. A typo such as "querry" returns None
silently, and the eval runs on bad data without any error. A
dataclass fixes the field names, so the same typo fails immediately.

What we are trying to achieve
-----------------------------
- Describe one eval case with an EvalCase dataclass (id, query,
  expected), so a typo in a field name fails loudly instead of
  silently returning None.
- Load the JSONL file with load_jsonl() from Lesson 06 and turn each
  record into an EvalCase with load_typed_dataset().
- Print each case, so we can check the typed objects match the file.

Run it from this folder:
    python Lesson_07_TypedEvalCaseDataclass.py
"""

from dataclasses import dataclass
from pathlib import Path

from Lesson_06_StoreDatasetAsJSONL import load_jsonl


@dataclass(frozen=True)
class EvalCase:
    id: str
    query: str
    expected: str


def load_typed_dataset(path: Path) -> list[EvalCase]:
    records = load_jsonl(path)

    return [
        EvalCase(**record)
        for record in records
    ]


def main():
    path = (
        Path(__file__).resolve().parent.parent
        / "datasets"
        / "credit_report_v1.jsonl"
    )

    cases = load_typed_dataset(path)

    for case in cases:
        print(case.id)
        print(case.query)
        print(case.expected)
        print("-" * 50)

    print(f"Loaded {len(cases)} typed cases")


if __name__ == "__main__":
    main()