"""
Lesson 15: Ideal Discounted Cumulative Gain (IDCG)

Business scenario:
Work out the best possible ranking score
for the eligible credit cards at a given cutoff K.

Learning objectives:
1. Sort relevance grades from highest to lowest.
2. Apply the cutoff K.
3. Use IDCG as the denominator for NDCG.

Run:
    python3 Beginner/Lesson_15_IDCGCal.py

Dependencies:
    Python standard library only.
"""

if __package__:
    from .Lesson_15_DCGCal import calculate_dcg
else:
    from Lesson_15_DCGCal import calculate_dcg


def calculate_idcg(
    relevance: dict[str, int],
    k: int,
) -> float:
    """
    IDCG = Ideal Discounted Cumulative Gain.

        IDCG represents the best possible DCG score,
        obtained by sorting all available relevance
        grades from highest to lowest.

    Example:
        Ideal ranking  = [C01, C02, C03]
        Ideal grades   = [3, 2, 2]

        Ideal DCG  = 10.3928
    """

    # Validate the cutoff.
    if k <= 0:
        raise ValueError("K must be positive")

    # Sort all trusted relevance grades from highest
    # to lowest, then select the best K grades.
    ideal_grades = sorted(
        relevance.values(),
        reverse=True,
    )[:k]

    # Calculate the best possible discounted gain.
    ideal_dcg = calculate_dcg(ideal_grades)

    return ideal_dcg


def main() -> None:
    """Run business scenarios through calculate_idcg."""

    relevance = {"C01": 3, "C02": 2, "C03": 2}

    # Each scenario has a business description and the expected score.
    scenarios = [
        {
            "id": "IDCG001",
            "description": "Docstring example: best ranking of three cards at K = 3",
            "k": 3,
            "expected": 10.3928,
        },
        {
            "id": "IDCG002",
            "description": "Cutoff K = 1: only the best card counts",
            "k": 1,
            "expected": 7.0,
        },
        {
            "id": "IDCG003",
            "description": "Cutoff K = 2: the two best cards count",
            "k": 2,
            "expected": 8.8928,
        },
        {
            "id": "IDCG004",
            "description": "Cutoff K larger than the number of cards",
            "k": 5,
            "expected": 10.3928,
        },
    ]

    passed_count = 0

    for scenario in scenarios:

        result = calculate_idcg(
            relevance,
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
