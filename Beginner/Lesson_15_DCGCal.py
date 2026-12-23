"""
Lesson 15: Discounted Cumulative Gain (DCG)

Business scenario:
Score a ranked list of credit card recommendations,
where highly relevant cards near the top earn more credit.

Learning objectives:
1. Understand relevance grades and gains.
2. See how position discounts a result.
3. Compare rankings with the same grades in different orders.

Run:
    python3 Beginner/Lesson_15_DCGCal.py

Dependencies:
    Python standard library only.
"""

from math import log2


# ==========================================================
# 9. DISCOUNTED CUMULATIVE GAIN (DCG)
# ==========================================================

def calculate_dcg(
    grades: list[int],
) -> float:
    """
    DCG = How valuable is my ranked list?

    Meaning:
        Not all relevant products are equally relevant.

        A highly relevant product at position 1 should
        contribute more than the same product at position 5.

    Understand the terminology:

        Gain:
            How valuable is a product?

        Discount:
            Reduce its contribution at lower positions.

        Cumulative:
            Add all product contributions together.

    Formula:
        Gain = 2 ** relevance_grade - 1

        Discount = log2(rank + 1)

        Contribution = Gain / Discount

        DCG = Sum of all contributions

    Relevance grades and gains:

        Grade 0 = 2**0 - 1 = 0
        Grade 1 = 2**1 - 1 = 1
        Grade 2 = 2**2 - 1 = 3
        Grade 3 = 2**3 - 1 = 7

    Example:
        Actual ranking = [C06, C01, C02]
        Grades         = [0, 3, 2]

        Rank 1:
            Gain = 0
            Discount = log2(2) = 1
            Contribution = 0

        Rank 2:
            Gain = 7
            Discount = log2(3) = 1.585
            Contribution = 4.4165

        Rank 3:
            Gain = 3
            Discount = log2(4) = 2
            Contribution = 1.5000

        DCG = 0 + 4.4165 + 1.5000
            = 5.9165

    Important:
        DCG is not limited to a range of 0 to 1.

        We need NDCG to compare actual DCG against
        the best possible DCG.

    Memory tip:
        DCG = Total value of the ranked results,
              with lower positions receiving less credit.
    """

    # Initialise the running total.
    total_gain = 0.0

    # Iterate through relevance grades in ranked order.
    for rank, grade in enumerate(grades, start=1):

        # Calculate the value of the relevance grade.
        gain = 2 ** grade - 1

        # Calculate the discount for the current position.
        discount = log2(rank + 1)

        # Calculate the discounted product value.
        contribution = gain / discount

        # Add this product's value to the running total.
        total_gain += contribution

    # Return the sum of all discounted gains.
    return total_gain


def main() -> None:
    """Run business scenarios through calculate_dcg."""

    # Each scenario has a business description and the expected score.
    scenarios = [
        {
            "id": "DCG001",
            "description": "Docstring example: irrelevant card first, then grade 3 and grade 2",
            "grades": [0, 3, 2],
            "expected": 5.9165,
        },
        {
            "id": "DCG002",
            "description": "Best order: most relevant card first",
            "grades": [3, 2, 2],
            "expected": 10.3928,
        },
        {
            "id": "DCG003",
            "description": "Same cards, but the grade 3 card is pushed down to position 2",
            "grades": [2, 3, 2],
            "expected": 8.9165,
        },
        {
            "id": "DCG004",
            "description": "Single highly relevant card in position 1",
            "grades": [3],
            "expected": 7.0,
        },
        {
            "id": "DCG005",
            "description": "No recommendations returned",
            "grades": [],
            "expected": 0.0,
        },
    ]

    passed_count = 0

    for scenario in scenarios:

        result = calculate_dcg(
            scenario["grades"],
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
