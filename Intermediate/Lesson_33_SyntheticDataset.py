"""
Lesson 33: Synthetic Dataset Generation

Synthetic dataset = Artificially generated examples
used to expand evaluation coverage.

What is evaluated: the structure of each generated case, not
whether its label is correct.

Scenarios: 9 cases = 3 intents x 3 categories
    Intents    - account_access, credit_report, credit_score
    Categories - happy_path, paraphrase, noisy_input

How each case is marked:
    Accepted - valid structure and not a duplicate. Saved as PENDING.
    Rejected - invalid structure or a duplicate question. Not saved.

Important:
    Generated labels require human verification.

Run:
    python Intermediate/Lesson_33_SyntheticDataset.py

Live AI calls: 1

Needs Lesson 27 in the same folder.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from Lesson_27_RetrievalEval import PROJECT_ROOT, ask_model


class SyntheticCase(BaseModel):
    """The structure every generated case must have."""

    # Reject wrong types and unexpected fields instead of fixing them silently.
    model_config: ConfigDict = ConfigDict(
        strict=True,
        extra="forbid",
        str_strip_whitespace=True,
    )

    query: str = Field(min_length=5)

    expected: Literal[
        "account_access",
        "credit_report",
        "credit_score",
    ]

    category: Literal[
        "happy_path",
        "paraphrase",
        "noisy_input",
    ]

def generate_dataset_with_llm() -> list[dict]:
    """Generate candidate evaluation cases."""

    prompt: str = """
Generate exactly 9 fictional UK credit support questions.

Create three questions for each intent:
account_access: login and password problems
credit_report: missing or incorrect report information
credit_score: score changes and credit score questions

For each intent create:
one happy_path
one paraphrase
one noisy_input

Do not include real personal information.

Return only a JSON array of objects containing:
query, expected, category.
"""

    raw: str = ask_model(prompt)

    records: list[dict] = json.loads(raw)

    if not isinstance(records, list):
        raise ValueError("Expected a JSON array")

    return records


def main() -> None:
    """Generate cases, check them, then save the accepted ones."""

    records: list[dict] = generate_dataset_with_llm()

    seen: set[str] = set()
    accepted: list[dict] = []
    rejected: list[dict] = []

    for index, record in enumerate(records, start=1):

        try:
            case: SyntheticCase = SyntheticCase.model_validate(record)

            # Normalise questions for exact duplicate detection.
            key: str = " ".join(case.query.casefold().split())

            if key in seen:
                raise ValueError("Duplicate question")

            seen.add(key)

            accepted.append({
                "id": f"SYN{index:03d}",
                **case.model_dump(),
                "review_status": "PENDING",
            })

        except ValueError as exc:
            # Pydantic's ValidationError is a ValueError, so it lands here too.
            rejected.append({
                "record": index,
                "error": str(exc),
            })

    # The UTC time acts as the version, so each run gets its own file.
    timestamp: str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    output: Path = (
        PROJECT_ROOT
        / "datasets"
        / f"synthetic_candidates_{timestamp}.jsonl"
    )

    # Mode "x" stops with an error rather than overwriting an existing file.
    with output.open("x", encoding="utf-8") as file:

        for case in accepted:
            file.write(json.dumps(case) + "\n")

    print("\nDATASET GENERATION SUMMARY")
    print("Generated:", len(records))
    print("Structurally accepted:", len(accepted))
    print("Rejected:", len(rejected))

    for case in accepted:
        print(case)

    for error in rejected:
        print("Rejected:", error)

    print("\nCoverage:")

    for label in (
        "account_access",
        "credit_report",
        "credit_score",
    ):
        for category in (
            "happy_path",
            "paraphrase",
            "noisy_input",
        ):
            count: int = sum(
                case["expected"] == label
                and case["category"] == category
                for case in accepted
            )

            print(label, category, count)

    print("Saved candidates:", output)
    print("Human review is required before use.")


if __name__ == "__main__":
    main()
