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