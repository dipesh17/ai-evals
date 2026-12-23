"""
Lesson 15: F1 Score

Business scenario:
Balance how correct the AI's credit card picks are
against how many of the eligible cards it found.

Learning objectives:
1. Combine Precision and Recall into one score.
2. See why F1 is a harmonic mean.
3. Notice how an imbalance pulls F1 down.

Run:
    python3 Beginner/Lesson_15_F1Cal.py

Dependencies:
    Python standard library only.
"""

# ==========================================================
# 4. F1 SCORE
# ==========================================================

def calculate_f1(
    precision: float,
    recall: float,
) -> float:
    """
    F1 = How well did I balance Precision and Recall?

    Meaning:
        F1 combines Precision and Recall into one score.

        A good AI should ideally return relevant products
        without missing too many relevant products.

    Formula:
        F1 = 2 * Precision * Recall / (Precision + Recall)

    Example:
        Precision = 100% = 1.0
        Recall    = 60%  = 0.6

        F1 = 2 * 1.0 * 0.6 / (1.0 + 0.6)
           = 1.2 / 1.6
           = 0.75
           = 75%

    Why not use a normal average?

        F1 is a harmonic mean, not an arithmetic mean.

        It penalises an imbalance between Precision
        and Recall more strongly.

    Example:
        Precision = 100%
        Recall    = 20%

        Normal average = 60%
        F1             = 33.33%

    What F1 cares about:
        Both correctness and coverage.

    What F1 ignores:
        The order of returned products.
        Different degrees of product relevance.

    Memory tip:
        F1 = Balance between Precision and Recall.
    """

    # Avoid division by zero when both metrics are zero.
    if precision + recall == 0:
        return 0.0

    # Calculate the harmonic mean.
    return (
        2 * precision * recall
        / (precision + recall)
    )


def main() -> None:
    """Run business scenarios through calculate_f1."""

    # Each scenario has a business description and the expected score.
    scenarios = [
        {
            "id": "F1001",
            "description": "Balanced: precision and recall both 80%",
            "precision": 0.8,
            "recall": 0.8,
            "expected": 0.8,
        },
        {
            "id": "F1002",
            "description": "Docstring example: every pick correct, but only 60% of eligible cards found",
            "precision": 1.0,
            "recall": 0.6,
            "expected": 0.75,
        },
        {
            "id": "F1003",
            "description": "Imbalance: every pick correct, but only 20% of eligible cards found",
            "precision": 1.0,
            "recall": 0.2,
            "expected": 0.3333,
        },
        {
            "id": "F1004",
            "description": "Nothing correct and nothing found",
            "precision": 0.0,
            "recall": 0.0,
            "expected": 0.0,
        },
    ]

    passed_count = 0

    for scenario in scenarios:

        result = calculate_f1(
            scenario["precision"],
            scenario["recall"],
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
