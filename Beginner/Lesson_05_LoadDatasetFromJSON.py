"""
Lesson 05 - Load the eval cases from a dataset file

Scenario
--------
Same credit bureau support chatbot as Lessons 02 to 04, but the
customer messages now come from a credit report support dataset
instead of being typed into the code. Each case is a customer query
with the label the chatbot should return, such as:
unrecognised_account, incorrect_information, missing_account,
credit_search, general_enquiry, or out_of_scope.

Why
---
Hard-coded cases mean every new case is a code edit, and the dataset
cannot be reviewed on its own. A data file lets people add cases
without touching code, and printing the cases before a run shows
exactly what is being tested.

What we are trying to achieve
-----------------------------
- Keep the test cases in datasets/credit_report_v1.json, so they can
  grow or change without editing the code.
- Load the file with load_dataset() and print each case, so we can
  read the dataset before running a model against it.

Run it from this folder:
    python Lesson_05_LoadDatasetFromJSON.py
"""

import json
from pathlib import Path

DATASET_PATH = (
    Path(__file__).resolve().parent.parent
    / "datasets"
    / "credit_report_v1.json"
)
def load_dataset(path):
    with path.open("r", encoding="utf-8") as file:
        cases = json.load(file)
    return cases

def main():
    cases = load_dataset(DATASET_PATH)

    print(f"Loaded {len(cases)} evaluation cases")
    print("-" * 50)

    for case in cases:
        print(f"ID: {case['id']}")
        print(f"Query: {case['query']}")
        print(f"Expected: {case['expected']}")
        print("-" * 50)

if __name__ == "__main__":
    main()