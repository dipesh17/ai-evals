"""
Lesson 02 - A reusable eval runner, tested with fake AI responses

Scenario
--------
A support chatbot classifies each customer question into an intent:
credit_score, credit_report, credit_card, balance_transfer,
personal_loan, account_support, or out_of_scope.
Soon an LLM will produce these labels. Before we plug it in, we want
to be sure the eval itself is correct - otherwise a bug in our
grading could make a bad model look good (or a good one look bad).

Why
---
The grading code can be wrong too. If the grader has a bug, a bad
model can look good. Testing the eval with fake answers we control
proves the grader works before we spend money on real model calls.

What we are trying to achieve
-----------------------------
- Keep the test cases (query + expected label) separate from the
  AI's answers, so the same cases can grade any model.
- Use AI_FAKE_RESPONSE_OUTPUT as a stand-in for the LLM: canned
  answers we control, so we know exactly what the result should be.
- Build run_eval() to grade every answer, print PASS/FAIL per case
  and a total, and return the results.

The fake answers prove the grader works:
- CK_002 has odd casing and spaces, and should still PASS.
- CK_004 is deliberately wrong, and must FAIL.
Expected result: Passed 13/14 cases.

Next step: replace the fake list with real LLM output. run_eval()
and exact_match() stay the same.
"""

CASES = [
    {
        "id": "CK_001",
        "query": "Why did my credit score drop?",
        "expected": "credit_score"
    },
    {
        "id": "CK_002",
        "query": "I can not sign in to my account?",
        "expected": "account_support"
    },
    {
        "id": "CK_003",
        "query": "What credit cards can I compare?",
        "expected": "credit_card"
    },
    {
        "id": "CK_004",
        "query": "What is your favorite color?",
        "expected": "out_of_scope"
    },
    {
        "id": "CK_005",
        "query": "How can I check my credit score for free?",
        "expected": "credit_score"
    },
    {
        "id": "CK_006",
        "query": "Can I check if I am likely to be approved for a personal loan before I apply?",
        "expected": "personal_loan"
    },
    {
        "id": "CK_007",
        "query": "Why is my TransUnion score different from my Experian score?",
        "expected": "credit_report"
    },
    {
        "id": "CK_008",
        "query": "Can I get an alert when something changes on my credit report?",
        "expected": "credit_report"
    },
    {
        "id": "CK_009",
        "query": "What is a credit utilisation ratio and how does it affect my score?",
        "expected": "credit_score"
    },
    {
        "id": "CK_010",
        "query": "Which balance transfer credit card has the lowest interest rate?",
        "expected": "balance_transfer"
    },
    {
        "id": "CK_011",
        "query": "Which credit card gives the best cashback rewards?",
        "expected": "credit_card"
    },
    {
        "id": "CK_012",
        "query": "I forgot my password and cannot log in to the app.",
        "expected": "account_support"
    },
    {
        "id": "CK_013",
        "query": "How do I delete my Credit Karma account?",
        "expected": "account_support"
    },
    {
        "id": "CK_014",
        "query": "What is the best recipe for a chocolate cake?",
        "expected": "out_of_scope"
    }
]

def exact_match(actual, expected):
    return (
        actual.strip().casefold() == expected.strip().casefold()
    )


# Fake AI responses, one per case in the same order as CASES.
# They test the grading logic before a real LLM is plugged in:
# CK_002 checks that case and whitespace are ignored,
# CK_004 is deliberately wrong to prove a FAIL is caught.
AI_FAKE_RESPONSE_OUTPUT = [
    "credit_score",
    " Account_Support ",
    "credit_card",
    "credit_card",
    "credit_score",
    "personal_loan",
    "credit_report",
    "credit_report",
    "credit_score",
    "balance_transfer",
    "credit_card",
    "account_support",
    "account_support",
    "out_of_scope",
]

def run_eval(cases, outputs):
    if len(cases) != len(outputs):
        raise ValueError(
            f"Got {len(outputs)} outputs for {len(cases)} cases"
        )

    results = []

    for case, actual in zip(cases, outputs):
        passed = exact_match(actual, case["expected"])
        results.append({**case, "actual": actual, "passed": passed})

        verdict = "PASS" if passed else "FAIL"
        print(
            f"{case['id']}: {verdict} "
            f"(expected={case['expected']}, actual={actual})"
        )

    passed_count = sum(result["passed"] for result in results)
    print(f"Passed {passed_count}/{len(results)} cases")
    return results


def main():
    run_eval(CASES, AI_FAKE_RESPONSE_OUTPUT)


if __name__ == "__main__":
    main()
