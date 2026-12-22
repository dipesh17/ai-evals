"""
Lesson 11: Numerical Evaluation

Business scenario:
Evaluate AI-generated monthly loan repayments.

Learning objectives:
1. Understand absolute numerical error.
2. Evaluate numbers using a tolerance.
3. Use Decimal for monetary values.

Run from the project root:
    python Beginner/Lesson_11.py

No external dependencies or LLM calls required.
"""

from decimal import Decimal


def numerical_match(
    actual: Decimal,
    expected: Decimal,
    tolerance: Decimal,
) -> bool:
    """
    Return True when the absolute difference
    between actual and expected is within tolerance.

    The tolerance must be non-negative.
    """

    # A negative tolerance is not meaningful.
    if tolerance < 0:
        raise ValueError("Tolerance cannot be negative")

    # abs() measures the difference regardless
    # of whether the AI overestimates or underestimates.
    difference = abs(actual - expected)

    # Equality is accepted at the tolerance boundary.
    return difference <= tolerance


def main() -> None:
    """Demonstrate numerical evaluation."""

    # Use strings to construct exact decimal values.
    expected = Decimal("156.68")
    actual = Decimal("156.70")
    tolerance = Decimal("0.05")

    # Evaluate the hypothetical AI response.
    passed = numerical_match(
        actual,
        expected,
        tolerance,
    )

    # Convert the Boolean result into a readable status.
    status = "PASS" if passed else "FAIL"

    print(f"Expected: £{expected:.2f}")
    print(f"Actual: £{actual:.2f}")
    print(f"Tolerance: £{tolerance:.2f}")
    print(f"Difference: £{abs(actual - expected):.2f}")
    print(f"Result: {status}")


if __name__ == "__main__":
    main()