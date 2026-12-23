"""
Lesson 15: Recall@K

Business scenario:
Check how many of the relevant credit cards appear in
the first K results a customer sees.

Learning objectives:
1. Divide by all relevant items, not by K.
2. See how the cutoff limits recall.
3. Apply this to RAG retrieval, where missing documents hurt answers.

Run:
    python3 Beginner/Lesson_15_RecallAtKCal.py

Dependencies:
    Python standard library only.
"""

if __package__:
    from .Lesson_15_RecallCal import calculate_recall
else:
    from Lesson_15_RecallCal import calculate_recall


# ==========================================================
# 6. RECALL@K
# ==========================================================

def recall_at_k(
    actual: list[str],
    expected: list[str],
    k: int,
) -> float:
    """
    RECALL@K = How many correct answers did I find in top K?

    Meaning:
        Of all relevant products available,
        how many appear in the first K results?

    Formula:
        Recall@K = Relevant items in top K / Total relevant

    Example:
        Expected = [C01, C02, C03, C04, C05]
        Actual   = [C06, C01, C02, C03]

        K = 2

        Top 2 = [C06, C01]

        Relevant products in top 2 = 1
        Total relevant products    = 5

        Recall@2 = 1 / 5 = 20%

    IMPORTANT DIFFERENCE:

        Precision@2 = 1 / 2 = 50%
        Recall@2    = 1 / 5 = 20%

        Precision@K divides by K.
        Recall@K divides by ALL relevant products.

    Real-world RAG example:
        There are 5 relevant documents in a knowledge base.

        The retrieval system returns 3 documents,
        but only 2 are relevant.

        Recall@3 = 2 / 5 = 40%

        The LLM may not receive all the information
        required to answer the customer correctly.

    What Recall@K cares about:
        Relevant information retrieved within the cutoff.

    What Recall@K ignores:
        Relevant products outside the cutoff.
        Exact ordering within the top K.

    Memory tip:
        Recall@K = Coverage within visible results.
    """

    # Validate the cutoff.
    if k <= 0:
        raise ValueError("K must be positive")

    # Select only the first K recommendations.
    top_k = actual[:k]

    # Reuse Recall instead of duplicating its logic.
    # The expected list remains unchanged.
    return calculate_recall(top_k, expected)


def main() -> None:
    """Run business scenarios through recall_at_k."""

    # Each scenario has a business description and the expected score.
    scenarios = [
        {
            "id": "RK001",
            "description": "Three of the five relevant cards are in the top 3",
            "returned": ["C01", "C02", "C03", "C06"],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "k": 3,
            "expected": 0.6,
        },
        {
            "id": "RK002",
            "description": "Relevant cards exist, but only outside the top 2",
            "returned": ["C06", "C07", "C01", "C02", "C03"],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "k": 2,
            "expected": 0.0,
        },
        {
            "id": "RK003",
            "description": "K is larger than the list, so every returned card counts",
            "returned": ["C01", "C02"],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "k": 10,
            "expected": 0.4,
        },
        {
            "id": "RK004",
            "description": "RAG example: 2 of 5 relevant documents retrieved in top 3",
            "returned": ["C01", "C06", "C02"],
            "relevant": ["C01", "C02", "C03", "C04", "C05"],
            "k": 3,
            "expected": 0.4,
        },
    ]

    passed_count = 0

    for scenario in scenarios:

        result = recall_at_k(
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
