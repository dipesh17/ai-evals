"""
Lesson 11 - Numerical Evaluation: is a monthly repayment figure close enough?

Scenario
--------
A loan assistant tells a customer their monthly repayment is £156.70.
The correct figure is £156.68. Is that answer acceptable?

Why
---
Text labels are checked with exact match, but numbers rarely come back
exactly right. A calculated amount can differ by a few pence from the
expected value. Strict equality would fail a correct answer, and a
loose check could pass a wrong one. A tolerance lets us say how close
is close enough, and Decimal keeps money values exact.

What we are trying to achieve
-----------------------------
- Measure the absolute difference between the AI's number and the
  expected number.
- Accept the answer only when that difference is within a tolerance.
- Use Decimal so that pound amounts are not affected by float rounding.

Learning objectives:
1. Understand absolute numerical error.
2. Evaluate numbers using a tolerance.
3. Use Decimal for monetary values.

Run from the project root:
    python Beginner/Lesson_11_NumericalEval.py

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

    # abs() measures the difference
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