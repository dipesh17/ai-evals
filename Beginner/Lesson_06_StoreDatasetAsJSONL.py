"""
Lesson 06 - Store the eval cases as JSONL, one case per line

Scenario
--------
Same credit bureau support chatbot as Lesson 05, with the same six
credit report cases. The dataset is a single JSON list today, but it
will grow, and results from each run are already saved as JSONL in
Lesson 04. JSONL (one JSON object per line) is easier to append to,
stream, and compare line by line in a diff.

Why
---
A JSON list has to be rewritten in full to add one case, so a diff
shows the whole file changed. JSONL lets us append one line per case
and see exactly what changed. It can also be read one line at a time,
which keeps large files manageable.

What we are trying to achieve
-----------------------------
- Convert datasets/credit_report_v1.json into
  datasets/credit_report_v1.jsonl with convert_to_jsonl(), reusing
  load_dataset() from Lesson 05.
- Read the JSONL file back with load_jsonl(), skipping blank lines.
- Print each case's id and expected label, so we can check that no
  case was lost or changed in the conversion.

Expected result: Loaded 6 cases, CR001 to CR006.

Run it from this folder:
    python Lesson_06_StoreDatasetAsJSONL.py
"""

import json
from pathlib import Path

from Lesson_05_LoadDatasetFromJSON import load_dataset


DATASET_DIR = Path(__file__).resolve().parent.parent / "datasets"


def convert_to_jsonl(source, destination):
    cases = load_dataset(source)

    with destination.open("w", encoding="utf-8") as file:
        for case in cases:
            line = json.dumps(case, ensure_ascii=False)
            file.write(line + "\n")


def load_jsonl(path):
    cases = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                case = json.loads(line)
                cases.append(case)

    return cases


def main():
    source = DATASET_DIR / "credit_report_v1.json"
    destination = DATASET_DIR / "credit_report_v1.jsonl"

    convert_to_jsonl(source, destination)

    cases = load_jsonl(destination)

    print(f"JSONL dataset: {destination.name}")
    print(f"Loaded {len(cases)} cases")

    for case in cases:
        print(case["id"], case["expected"])


if __name__ == "__main__":
    main()