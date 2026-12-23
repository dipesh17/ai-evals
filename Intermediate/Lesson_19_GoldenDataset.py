"""
Lesson 19: Golden Dataset Evaluation

Golden dataset = Trusted evaluation examples with
reviewed expected answers.

Development split = Improve the application.
Held-out split = Measure generalisation.

Business scenario:
A bank's support chatbot must route each incoming message to the
right back-office queue before a person picks it up:
  account_access: login, password and two-factor code problems
  credit_report: what is shown on the customer's credit file

Example message:
  "I forgot my password and the app keeps rejecting it."
  Expected label: account_access

A wrong route sends a locked-out customer to the credit team,
which adds days to their case. The team tunes the prompt using
the development split. The held-out split is checked only after
tuning, to see whether the prompt works on messages it has not
been shaped around.

The lesson asks: does the routing prompt work on new messages,
or only on the examples used to build it?

Run:
    python Intermediate/Lesson_19_GoldenDataset.py
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from llm_adapter import ask_model


PROVIDER = "claude"
MODEL = None

DATASET_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "credit_support_golden_v1.jsonl"
)


def load_dataset(path):
    """Read independent JSON records from a JSONL file."""

    with path.open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def evaluate_case(case):
    """Generate and grade a real classification."""

    prompt = (
        "Classify the customer question using exactly "
        "one of these labels:\n"
        "account_access: login and password issues\n"
        "credit_report: credit report information issues\n"
        "Return only the label.\n"
        f"Question: {case['query']}"
    )

    try:
        response = ask_model(prompt, PROVIDER, MODEL)

        # Normalise the model's response.
        actual = response.strip().lower()

        # Exact match against the trusted reference label.
        passed = actual == case["expected"]

        return {
            **case,
            "actual": actual,
            "status": "PASS" if passed else "FAIL",
            "error": None,
        }

    except Exception as exc:
        return {
            **case,
            "actual": None,
            "status": "ERROR",
            "error": str(exc),
        }


def main():

    cases = load_dataset(DATASET_PATH)

    results = []

    for case in cases:
        result = evaluate_case(case)
        results.append(result)

    print("\nFINAL EVALUATION SUMMARY")

    for result in results:
        print(
            result["id"],
            result["split"],
            result["status"],
            result["error"] or result["actual"],
        )

    # Report development and held-out results separately.
    for split in ("development", "held_out"):

        group = [
            result for result in results
            if result["split"] == split
        ]

        passed = sum(
            result["status"] == "PASS"
            for result in group
        )

        errors = sum(
            result["status"] == "ERROR"
            for result in group
        )

        if group:
            pass_rate = passed / len(group)

            print(
                f"{split}: {passed}/{len(group)} "
                f"passed ({pass_rate:.1%}), "
                f"errors={errors}"
            )


if __name__ == "__main__":
    main()