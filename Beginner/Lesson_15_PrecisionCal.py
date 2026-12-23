"""
Lesson 15: Precision

Business scenario:
Check how many of the credit cards the AI returned
were actually relevant to the customer.

Learning objectives:
1. Measure correctness of returned results.
2. Understand that Precision ignores missed products.
3. Handle duplicate and empty results.

Run:
    python3 Beginner/Lesson_15_PrecisionCal.py

Dependencies:
    Python standard library only.
"""

# ==========================================================
# 2. PRECISION
# ==========================================================

def calculate_precision(
    actual: list[str],
    expected: list[str],
) -> float:
    """
    PRECISION = How correct were my selections?

    Meaning:
        Of all the products returned by the AI,
        how many were actually relevant?

    Formula:
        Precision = Correct matches / Total returned

        Precision = TP / (TP + FP)

    Example:
        Expected = [C01, C02, C03, C04, C05]
        Actual   = [C01, C02, C03]

        Correct matches = 3
        Total returned  = 3

        Precision = 3 / 3 = 100%

    Important:
        The AI forgot to return C04 and C05.

        Precision does NOT care about missing products.

        As long as all the returned products are relevant,
        Precision is 100%.

    What Precision cares about:
        Irrelevant products returned by the AI.

    What Precision ignores:
        Relevant products missed by the AI.
        The order of returned products.

    Memory tip:
        Precision = Correctness of my selections.
    """

    # Convert returned products into a set of unique IDs.
    actual_set = set(actual)

    # Convert expected products into a set of unique IDs.
    expected_set = set(expected)

    # The & operator finds common items in both sets.
    # These are the correctly returned products.
    matches = actual_set & expected_set

    # If no products were returned, avoid division by zero.
    if not actual_set:
        return 0.0

    # Divide correct matches by the number of returned items.
    return len(matches) / len(actual_set)


def main() -> None:
    """Run business scenarios through calculate_precision."""

    # Each scenario has a business description and the expected score.
    scenarios = [
        {
            "id": "P001",
            "description": "Every returned card is relevant",
            "returned": ["C01", "C02", "C03"],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "expected": 1.0,
        },
        {
            "id": "P002",
            "description": "Half of the returned cards are relevant",
            "returned": ["C01", "C06", "C02", "C07"],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "expected": 0.5,
        },
        {
            "id": "P003",
            "description": "No returned card is relevant",
            "returned": ["C08", "C09"],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "expected": 0.0,
        },
        {
            "id": "P004",
            "description": "Nothing returned",
            "returned": [],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "expected": 0.0,
        },
        {
            "id": "P005",
            "description": "Duplicate card counted once",
            "returned": ["C01", "C01", "C06"],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "expected": 0.5,
        },
    ]

    passed_count = 0

    for scenario in scenarios:

        result = calculate_precision(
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
