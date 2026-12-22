"""
Lesson 08 - Validate the dataset before running any eval

Scenario
--------
Same credit bureau support chatbot as Lessons 05 to 07, using
datasets/credit_report_v1.jsonl. As the dataset grows, people add
and edit cases by hand, and a bad record can slip in.

Why
---
The eval score is only as trustworthy as the dataset behind it.
A broken case usually does not crash the eval - it quietly makes
the score wrong. So the dataset must satisfy these rules:

Rule                            Invalid example        Why it matters
------------------------------  ---------------------  ------------------------------
Every record must be an object  JSON number or array   No fields to read at all
Required fields must exist      Missing expected       Run crashes halfway, wasting
                                                       the model calls already made
Fields must be strings          "id": 123              Later string steps (strip,
                                                       compare) break or mismatch
Fields cannot be empty          "query": ""            Model is asked nothing, so its
                                                       answer means nothing
IDs must be unique              Two CR001 records      Case counted twice; results
                                                       can't be traced to one case
Expected labels must be allowed "expected": "unknown"  Can never match, so a correct
                                                       answer is marked FAIL
Dataset cannot be empty         Zero records           "0 of 0 passed" looks like
                                                       success but tested nothing

Checking the file before calling any model catches all of these
cheaply, and points at the exact line to fix.

What we are trying to achieve
-----------------------------
- Check every record with validate_record(): it must be a JSON
  object with id, query and expected as non-empty strings, and
  expected must be one of ALLOWED_LABELS.
- Load the file with load_validated_dataset(), turning each record
  into an EvalCase from Lesson 07 and rejecting duplicate ids.
- Stop with a DatasetValidationError that names the line number and
  the problem, so a bad record is easy to find and fix.

Expected result: Validation successful: 6 cases

Run it from this folder:
    python Lesson_08_ValidateDatasetRecords.py
"""

import json
from pathlib import Path

from Lesson_07_TypedEvalCaseDataclass import EvalCase


ALLOWED_LABELS = {
    "unrecognised_account",
    "incorrect_information",
    "missing_account",
    "credit_search",
    "general_enquiry",
    "out_of_scope",
}

REQUIRED_FIELDS = {"id", "query", "expected"}


class DatasetValidationError(ValueError):
    pass


def validate_record(record: dict) -> EvalCase:

    if not isinstance(record, dict):
        raise DatasetValidationError(
            "Record must be a JSON object"
        )

    missing = REQUIRED_FIELDS - record.keys()

    if missing:
        raise DatasetValidationError(
            f"Missing fields: {sorted(missing)}"
        )

    for field in REQUIRED_FIELDS:
        value = record[field]

        if not isinstance(value, str):
            raise DatasetValidationError(
                f"{field} must be a string"
            )

        if not value.strip():
            raise DatasetValidationError(
                f"{field} cannot be empty"
            )

    if record["expected"] not in ALLOWED_LABELS:
        raise DatasetValidationError(
            f"Invalid label: {record['expected']}"
        )

    return EvalCase(
        id=record["id"].strip(),
        query=record["query"].strip(),
        expected=record["expected"],
    )


def load_validated_dataset(path: Path) -> list[EvalCase]:

    cases = []
    seen_ids = set()

    try:
        with path.open("r", encoding="utf-8") as file:

            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                    case = validate_record(record)

                    if case.id in seen_ids:
                        raise DatasetValidationError(
                            f"Duplicate ID: {case.id}"
                        )

                except (
                    json.JSONDecodeError,
                    DatasetValidationError,
                ) as exc:
                    raise DatasetValidationError(
                        f"Line {line_number}: {exc}"
                    ) from exc

                seen_ids.add(case.id)
                cases.append(case)

    except FileNotFoundError as exc:
        raise DatasetValidationError(
            f"Dataset not found: {path}"
        ) from exc

    if not cases:
        raise DatasetValidationError(
            "Dataset contains no evaluation cases"
        )

    return cases


if __name__ == "__main__":

    path = (
        Path(__file__).resolve().parent.parent
        / "datasets"
        / "credit_report_v1.jsonl"
    )

    cases = load_validated_dataset(path)

    print(f"Validation successful: {len(cases)} cases")