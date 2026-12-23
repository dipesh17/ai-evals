"""
Lesson 15: Mean Reciprocal Rank (MRR)

Business scenario:
Measure how quickly customers find a relevant card
across many separate recommendation queries.

Learning objectives:
1. Average the RR values across queries.
2. See how one missed query lowers MRR.
3. Handle an empty set of queries.

Run:
    python3 Beginner/Lesson_15_MRRCal.py

Dependencies:
    Python standard library only.
"""

# ==========================================================
# 8. MEAN RECIPROCAL RANK (MRR)
# ==========================================================

def mean_reciprocal_rank(
    scores: list[float],
) -> float:
    """
    MRR = On average, how quickly do I find a correct result?

    Meaning:
        RR measures one customer query.

        MRR measures the average RR across multiple
        independent customer queries.

    Formula:
        MRR = Sum of Reciprocal Ranks / Number of queries

    Example:
        Customer 1: First relevant at rank 1 = RR 1.00
        Customer 2: First relevant at rank 2 = RR 0.50
        Customer 3: First relevant at rank 4 = RR 0.25
        Customer 4: No relevant result      = RR 0.00

        MRR = (1.00 + 0.50 + 0.25 + 0.00) / 4
            = 1.75 / 4
            = 0.4375

    Important:
        MRR is a dataset-level metric.

        It is not the average position of the first result.
        It is the average of the RECIPROCAL positions.

    What MRR cares about:
        How consistently relevant results appear early
        across multiple customer queries.

    What MRR ignores:
        Relevant results after the first match.

    Memory tip:
        MRR = Average RR across customer queries.
    """

    # Avoid division by zero for an empty score list.
    if not scores:
        return 0.0

    # Add all RR scores and divide by the query count.
    return sum(scores) / len(scores)


def main() -> None:
    """Run business scenarios through mean_reciprocal_rank."""

    # Each scenario has a business description and the expected score.
    scenarios = [
        {
            "id": "MRR001",
            "description": "Every query has a relevant card in position 1",
            "rr_scores": [1.0, 1.0, 1.0],
            "expected": 1.0,
        },
        {
            "id": "MRR002",
            "description": "Docstring example: positions 1, 2, 4 and one miss",
            "rr_scores": [1.0, 0.5, 0.25, 0.0],
            "expected": 0.4375,
        },
        {
            "id": "MRR003",
            "description": "Two good queries and one miss",
            "rr_scores": [1.0, 0.0, 0.5],
            "expected": 0.5,
        },
        {
            "id": "MRR004",
            "description": "No queries recorded",
            "rr_scores": [],
            "expected": 0.0,
        },
    ]

    passed_count = 0

    for scenario in scenarios:

        result = mean_reciprocal_rank(
            scenario["rr_scores"],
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
