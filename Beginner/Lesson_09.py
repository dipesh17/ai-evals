"""
Lesson 09 - Profile the dataset to see what it covers

Scenario
--------
Same credit bureau support chatbot as Lessons 05 to 08, using
datasets/credit_report_v2.jsonl. The new cases add harder inputs:
noisy typing, cross-intent queries, and a prompt injection attempt.

Why
---
A dataset can pass validation (Lesson 08) and still be too narrow to
trust. If a label has no cases, or most cases are easy, a high score
says little. Checking the spread first tells us what the score can and
cannot prove, so it runs before we trust any results.

What we are trying to achieve
-----------------------------
- Count the cases by expected label, difficulty and category with
  profile_dataset(), so gaps in coverage are easy to see.
- Print the counts, so we can spot a label with no cases or a
  dataset that is mostly easy cases.

Run it from this folder:
    python Lesson_09.py
"""

from collections import Counter
from pathlib import Path

from Lesson_06 import load_jsonl


def profile_dataset(records: list[dict]) -> dict:

    return {
        "total": len(records),
        "labels": Counter(
            record["expected"] for record in records
        ),
        "difficulty": Counter(
            record["difficulty"] for record in records
        ),
        "categories": Counter(
            record["category"] for record in records
        ),
    }


if __name__ == "__main__":

    path = (
        Path(__file__).resolve().parent.parent
        / "datasets"
        / "credit_report_v2.jsonl"
    )

    records = load_jsonl(path)

    profile = profile_dataset(records)

    print("Total cases:", profile["total"])

    for section in ("labels", "difficulty", "categories"):

        print(f"\n{section.upper()}")

        for name, count in profile[section].items():
            print(f"{name}: {count}")