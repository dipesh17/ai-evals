"""
Lesson 15: Normalised Discounted Cumulative Gain (NDCG)

Business scenario:
Check whether the most relevant credit cards appear
near the top of the list, compared with the ideal ranking.

Learning objectives:
1. Compare the AI ranking with the ideal ranking.
2. See why two rankings with the same products can score differently.
3. Read NDCG as a score from 0 to 1.

Run:
    python3 Beginner/Lesson_15_NDCGCal.py

Dependencies:
    Python standard library only.
"""

if __package__:
    from .Lesson_15_DCGCal import calculate_dcg
else:
    from Lesson_15_DCGCal import calculate_dcg


# ==========================================================
# 10. NORMALISED DISCOUNTED CUMULATIVE GAIN (NDCG)
# ==========================================================

def calculate_ndcg(
    actual: list[str],
    relevance: dict[str, int],
    k: int,
) -> float:
    """
    NDCG = How close is my ranking to the ideal ranking?

    Meaning:
        Measures whether the most relevant products
        appear near the top of the recommendation list.

    Formula:
        NDCG@K = Actual DCG@K / Ideal DCG@K

    IDCG = Ideal Discounted Cumulative Gain.

        IDCG represents the best possible DCG score,
        obtained by sorting all available relevance
        grades from highest to lowest.

    Example:
        Actual ranking = [C06, C01, C02]
        Actual grades  = [0, 3, 2]

        Ideal ranking  = [C01, C02, C03]
        Ideal grades   = [3, 2, 2]

        Actual DCG = 5.9165
        Ideal DCG  = 10.3928

        NDCG@3 = 5.9165 / 10.3928
               = approximately 0.5693

    Interpretation:
        NDCG = 1.0 means ideal ranking quality.
        NDCG = 0.0 means no positive discounted gain.

    WHY DO WE NEED NDCG?

        Ranking A = [C01, C02, C04]
        Grades    = [3, 2, 1]

        Ranking B = [C04, C02, C01]
        Grades    = [1, 2, 3]

        Both rankings contain the same products.

        Both have:
            Precision = 100%
            Recall    = 60%
            F1        = 75%
            RR        = 1.0

        However, Ranking A places the most relevant
        product first.

        NDCG rewards Ranking A with a higher score.

    What NDCG cares about:
        Relevance grade of each product.
        Position of each product.
        Missing highly relevant products within top K.

    What NDCG ignores:
        Products appearing outside the selected cutoff.

    Important:
        NDCG@3 = 1.0 does NOT mean all relevant
        products were returned.

        It means the top 3 results achieve the
        best possible discounted gain.

    Memory tip:
        NDCG = Best products in the best positions.
    """

    # Validate the cutoff.
    if k <= 0:
        raise ValueError("K must be positive")

    # Reject duplicate recommendations.
    # Otherwise, duplicates could inflate the score.
    if len(actual) != len(set(actual)):
        raise ValueError("Duplicate recommendations")

    # Select the top K products and retrieve their grades.
    # Unknown products receive a relevance grade of zero.
    actual_grades = [
        relevance.get(product, 0)
        for product in actual[:k]
    ]

    # Sort all trusted relevance grades from highest
    # to lowest, then select the best K grades.
    ideal_grades = sorted(
        relevance.values(),
        reverse=True,
    )[:k]

    # Calculate the discounted gain of the AI ranking.
    actual_dcg = calculate_dcg(actual_grades)

    # Calculate the best possible discounted gain.
    ideal_dcg = calculate_dcg(ideal_grades)

    # Avoid division by zero if no relevant products exist.
    if ideal_dcg == 0:
        return 0.0

    # Normalise actual ranking quality against ideal quality.
    return actual_dcg / ideal_dcg


def main() -> None:
    """Run business scenarios through calculate_ndcg."""

    relevance = {"C01": 3, "C02": 2, "C03": 2, "C04": 1, "C06": 0}

    # Each scenario has a business description and the expected score.
    scenarios = [
        {
            "id": "NDCG001",
            "description": "Docstring example: irrelevant card first",
            "actual": ["C06", "C01", "C02"],
            "expected": 0.5693,
        },
        {
            "id": "NDCG002",
            "description": "Ideal ranking: most relevant cards first",
            "actual": ["C01", "C02", "C03"],
            "expected": 1.0,
        },
        {
            "id": "NDCG003",
            "description": "Ranking A: most relevant card first, weaker card last",
            "actual": ["C01", "C02", "C04"],
            "expected": 0.9038,
        },
        {
            "id": "NDCG004",
            "description": "Ranking B: same products, weakest card first",
            "actual": ["C04", "C02", "C01"],
            "expected": 0.6151,
        },
        {
            "id": "NDCG005",
            "description": "No relevant cards in the top 3",
            "actual": ["C06", "C07"],
            "expected": 0.0,
        },
    ]

    passed_count = 0

    for scenario in scenarios:

        result = calculate_ndcg(
            scenario["actual"],
            relevance,
            3,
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
