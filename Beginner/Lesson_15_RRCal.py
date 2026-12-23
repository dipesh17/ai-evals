"""
Lesson 15: Reciprocal Rank (RR)

Business scenario:
Measure how far down the list a customer must look
before the first relevant credit card appears.

Learning objectives:
1. Find the position of the first relevant result.
2. Understand that RR ignores results after the first match.
3. Recognise the values for common positions.

Run:
    python3 Beginner/Lesson_15_RRCal.py

Dependencies:
    Python standard library only.
"""

# ==========================================================
# 7. RECIPROCAL RANK (RR)
# ==========================================================

def reciprocal_rank(
    actual: list[str],
    expected: list[str],
) -> float:
    """
    RR = How quickly did I find my first correct result?

    Meaning:
        Measures the position of the first relevant
        product in the AI-generated ranking.

    Formula:
        RR = 1 / Position of first relevant result

    Example:
        Expected = [C01, C02, C03, C04, C05]
        Actual   = [C06, C07, C01, C02]

        Position 1 = C06 = Irrelevant
        Position 2 = C07 = Irrelevant
        Position 3 = C01 = Relevant

        RR = 1 / 3 = 0.3333

    Common values:
        First relevant result at position 1 = 1.0000
        First relevant result at position 2 = 0.5000
        First relevant result at position 3 = 0.3333
        First relevant result at position 4 = 0.2500
        No relevant result                  = 0.0000

    Important:
        RR stops at the FIRST relevant result.

        It does not care how many other relevant
        products appear afterwards.

    Example:
        Ranking A = [C01, C02, C03]
        Ranking B = [C01, C06, C07]

        Both have RR = 1.0 because the first
        recommendation is relevant.

        However, their Precision and Recall differ.

    What RR cares about:
        Position of the first relevant result.

    What RR ignores:
        All results after the first relevant result.
        The degree of relevance.

    Memory tip:
        RR = Speed of finding the first useful answer.
    """

    # Convert expected products into a set.
    relevant = set(expected)

    # enumerate provides the position and product ID.
    # start=1 means the first position is 1, not 0.
    for rank, product in enumerate(actual, start=1):

        # Check whether the current product is relevant.
        if product in relevant:

            # Return immediately after the first match.
            return 1 / rank

    # No relevant product was found.
    return 0.0


def main() -> None:
    """Run business scenarios through reciprocal_rank."""

    # Each scenario has a business description and the expected score.
    scenarios = [
        {
            "id": "RR001",
            "description": "First card is relevant",
            "returned": ["C01", "C02"],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "expected": 1.0,
        },
        {
            "id": "RR002",
            "description": "Relevant card in position 2",
            "returned": ["C06", "C01"],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "expected": 0.5,
        },
        {
            "id": "RR003",
            "description": "Docstring example: first relevant card in position 3",
            "returned": ["C06", "C07", "C01", "C02"],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "expected": 0.3333,
        },
        {
            "id": "RR004",
            "description": "No relevant card returned",
            "returned": ["C06", "C07"],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "expected": 0.0,
        },
    ]

    passed_count = 0

    for scenario in scenarios:

        result = reciprocal_rank(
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
