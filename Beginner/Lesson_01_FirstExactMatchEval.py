"""
Lesson 01 - Your first eval: grade one answer at a time

Scenario
--------
A credit bureau's support assistant reads each customer request and
routes it to a team (e.g. "account_access", "record_dispute").
Before trusting it, we want to know: did it pick the right team?

Why
---
A single answer tells us nothing. A fixed list of cases with known
answers gives a score we can repeat and compare over time, so we can
tell whether the assistant is getting better or worse.

What we are trying to achieve
-----------------------------
- Write down test cases: the request, the label we EXPECT, and the
  label the assistant ACTUALLY gave.
- Compare expected vs actual with a simple exact-match check.
- Print PASS/FAIL for each case and a total score.

ticket-02 is wrong on purpose (a dispute routed to account_access),
so we can see that the check catches a mistake rather than passing
everything.
"""

cases = [
    {
        "id": "ticket-01",
        "request": "I forgot my password.",
        "expected": "account_access",
        "actual": "account_access",
    },
    {
        "id": "ticket-02",
        "request": "There is an entry on my report that I don't recognise.",
        "expected": "record_dispute",
        "actual": "account_access",
    }
]


def exact_match(expected, actual):
    return expected == actual


passed_count = 0

for case in cases:
    passed = exact_match(case["expected"], case["actual"])
    if passed:
        passed_count += 1

    verdict = "PASS" if passed else "FAIL"
    print(
        f"{case['id']}: {verdict} "
        f"(expected={case['expected']}, actual={case['actual']})"
    )

print(f"Passed {passed_count}/{len(cases)} cases")