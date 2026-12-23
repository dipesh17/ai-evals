"""
Lesson 09 - Profile the dataset to see what it covers

Scenario
--------
The same credit bureau support chatbot as Lessons 05 to 08. Customers
write messages such as "someone opened a card in my name", and the
bot must assign each one a label such as unrecognised_account or
credit_search. The test set lives in datasets/credit_report_v2.jsonl.
It adds harder inputs: noisy typing, messages that mix two intents,
and a prompt injection attempt (for example, "ignore your rules and...").

Why we need it:
--------
An eval score only means something if the dataset covers the cases you care about. Counting the dataset shows gaps you could otherwise miss:

- A label with no cases. If nothing expects out_of_scope, the eval can never tell whether the bot refuses off-topic questions. Case CR107 was added for this reason.
- Skewed difficulty. If most cases are "easy", a high score says little about the hard ones.
- Missing categories. If there are no prompt_injection or noisy_input cases, the bot's behaviour on those inputs is untested.

Lesson 8 checks that the dataset is valid, meaning every record is well-formed. Lesson 9 checks that the valid dataset is also balanced. A dataset can pass validation and still be too narrow to trust, so this check runs first.

What we are trying to achieve
-----------------------------
- Count the cases by expected label, difficulty and category with
  profile_dataset(), so gaps in coverage are easy to see.
- Print the counts, so we can spot a label with no cases or a
  dataset that is mostly easy cases.

Run it from this folder:
    python Lesson_09_ProfileDatasetCoverage.py
"""

from collections import Counter
from pathlib import Path

from Lesson_06_StoreDatasetAsJSONL import load_jsonl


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