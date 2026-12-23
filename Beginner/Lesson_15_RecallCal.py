"""
Lesson 15: Recall

Business scenario:
Check how many of the relevant credit cards the AI found,
whether or not it also returned irrelevant ones.

Learning objectives:
1. Measure coverage of the correct answers.
2. Understand that Recall penalises missed products.
3. Note that extra irrelevant results do not lower Recall.

Run:
    python3 Beginner/Lesson_15_RecallCal.py

Dependencies:
    Python standard library only.
"""

# ==========================================================
# 3. RECALL
# ==========================================================

def calculate_recall(
    actual: list[str],
    expected: list[str],
) -> float:
    """
    RECALL = How many of the correct answers did I find?

    Meaning:
        Of all the relevant products available,
        how many did the AI successfully return?

    Formula:
        Recall = Correct matches / Total relevant products

        Recall = TP / (TP + FN)

    Example:
        Expected = [C01, C02, C03, C04, C05]
        Actual   = [C01, C02, C03]

        Correct matches = 3
        Total relevant  = 5

        Recall = 3 / 5 = 60%

    Important:
        Although every returned product is correct,
        the AI forgot to return C04 and C05.

        Recall penalises these missing relevant products.

    Another example:
        If the AI returns all 10 products in the catalogue,
        Recall will be 100% because all 5 relevant products
        are included.

        However, Precision will only be 50% because
        5 irrelevant products were also returned.

    What Recall cares about:
        Relevant products missed by the AI.

    What Recall ignores:
        Additional irrelevant products returned.
        The order of returned products.

    Memory tip:
        Recall = Coverage of the correct answers.
    """

    # Create unique sets of returned and expected products.
    actual_set = set(actual)
    expected_set = set(expected)

    # Find the correctly returned products.
    matches = actual_set & expected_set

    # Avoid division by zero if no relevant products exist.
    if not expected_set:
        return 0.0

    # Unlike Precision, divide by the expected products.
    return len(matches) / len(expected_set)


def main() -> None:
    """Run business scenarios through calculate_recall."""

    # Each scenario has a business description and the expected score.
    scenarios = [
        {
            "id": "R001",
            "description": "Every relevant card is returned",
            "returned": ["C01", "C02", "C03", "C04", "C05"],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "expected": 1.0,
        },
        {
            "id": "R002",
            "description": "Three of the five relevant cards are returned",
            "returned": ["C01", "C02", "C03"],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "expected": 0.6,
        },
        {
            "id": "R003",
            "description": "Returned only irrelevant cards",
            "returned": ["C06", "C07"],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "expected": 0.0,
        },
        {
            "id": "R004",
            "description": "All 10 products returned, so every relevant card is included",
            "returned": ["C01", "C02", "C03", "C04", "C05", "C06", "C07", "C08", "C09", "C10"],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "expected": 1.0,
        },
        {
            "id": "R005",
            "description": "No relevant cards exist",
            "returned": ["C01"],
            "relevant": [],
            "expected": 0.0,
        },
    ]

    passed_count = 0

    for scenario in scenarios:

        result = calculate_recall(
            scenario["returned"],
            scenario["relevant"],
        )

        passed = round(result, 4) == scenario["expected"]

        passed_count += int(passed)

        status = "PASS" if passed else "FAIL"

        print(f"\nScenario: {scenario['id']}")
        print(f"Description: {scenario['description']}")
        print(f"Result: {result:.4f}")
        print(f"Status: {status}")

    print("\nSCENARIO SUMMARY")
    print(f"Passed: {passed_count}/{len(scenarios)}")


if __name__ == "__main__":
    main()
