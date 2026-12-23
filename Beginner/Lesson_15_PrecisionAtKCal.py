"""
Lesson 15: Precision@K

Business scenario:
Check how many of the first K credit cards shown in the
mobile app are relevant.

Learning objectives:
1. Evaluate only the visible top K results.
2. See how relevant items outside K are ignored.
3. Treat missing positions as misses.

Run:
    python3 Beginner/Lesson_15_PrecisionAtKCal.py

Dependencies:
    Python standard library only.
"""

# ==========================================================
# 5. PRECISION@K
# ==========================================================

def precision_at_k(
    actual: list[str],
    expected: list[str],
    k: int,
) -> float:
    """
    PRECISION@K = How correct were my first K selections?

    Meaning:
        Evaluate only the first K positions returned
        by the AI.

    Business scenario:
        The Credit Karma mobile application initially
        displays only the first 3 recommended credit cards.

        We want those visible recommendations to be relevant.

    Formula:
        Precision@K = Relevant items in top K / K

    Example:
        Expected = [C01, C02, C03, C04, C05]
        Actual   = [C06, C01, C02, C03]

        K = 2

        Top 2 = [C06, C01]

        C06 = Irrelevant
        C01 = Relevant

        Precision@2 = 1 / 2 = 50%

    Important:
        C02 and C03 are relevant but appear outside
        the top 2 positions.

        They do not contribute to Precision@2.

        If fewer than K products are returned,
        unfilled positions count as misses.

    What Precision@K cares about:
        Correctness within the first K positions.

    What Precision@K ignores:
        Relevant products outside the top K.
        Exact ordering within the top K.

    Memory tip:
        Precision@K = Correctness of visible results.
    """

    # K must be a positive number.
    if k <= 0:
        raise ValueError("K must be positive")

    # Python slicing selects the first K items.
    top_k = actual[:k]

    # Find relevant products within those positions.
    matches = set(top_k) & set(expected)

    # Divide by the requested number of positions.
    return len(matches) / k


def main() -> None:
    """Run business scenarios through precision_at_k."""

    # Each scenario has a business description and the expected score.
    scenarios = [
        {
            "id": "PK001",
            "description": "All top 3 cards are relevant",
            "returned": ["C01", "C02", "C03", "C06"],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "k": 3,
            "expected": 1.0,
        },
        {
            "id": "PK002",
            "description": "Relevant cards exist, but only outside the top 2",
            "returned": ["C06", "C07", "C01", "C02"],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "k": 2,
            "expected": 0.0,
        },
        {
            "id": "PK003",
            "description": "Only one card returned for K = 3, so two positions are misses",
            "returned": ["C01"],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "k": 3,
            "expected": 0.3333,
        },
        {
            "id": "PK004",
            "description": "Mixed top 5 with three relevant cards",
            "returned": ["C01", "C06", "C02", "C07", "C03"],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "k": 5,
            "expected": 0.6,
        },
    ]

    passed_count = 0

    for scenario in scenarios:

        result = precision_at_k(
            scenario["returned"],
            scenario["relevant"],
            scenario["k"],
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
