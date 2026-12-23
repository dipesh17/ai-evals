"""
Lesson 14: Business Rule Evaluation

Business scenario:
A credit card comparison app recommends one card to a customer.
A recommendation can be well formed and still be wrong. The AI
might invent a product, quote the wrong APR, or recommend a card
whose annual fee is above the customer's limit. This lesson checks
each recommendation against the trusted product catalogue, the
eligibility service and the customer's requirements (maximum annual
fee and minimum eligibility).

Learning objectives:
1. Understand domain-specific evaluation rules.
2. Detect hallucinated products and values.
3. Evaluate customer-specific constraints.
4. Return individual rule failures.

Run:
    python Beginner/Lesson_14_BusinessRuleEval.py

Dependencies:
    Python standard library only.

Assumption:
    The recommendation has already passed schema
    validation. All product information is synthetic.
"""

from decimal import Decimal
from typing import TypedDict

class Recommendation(TypedDict):
    product_id: str
    apr: float
    annual_fee: float
    eligibility_probability: float


class BusinessRuleCase(TypedDict):
    id: str
    recommendation: Recommendation


# Simulated trusted product catalogue.
PRODUCT_CATALOGUE = {
    "CARD001": {
        "apr": Decimal("24.9"),
        "annual_fee": Decimal("0"),
    },
    "CARD002": {
        "apr": Decimal("29.9"),
        "annual_fee": Decimal("95"),
    },
    "CARD003": {
        "apr": Decimal("34.9"),
        "annual_fee": Decimal("0"),
    },
}


# Simulated eligibility service results.
ELIGIBILITY = {
    "CARD001": Decimal("0.85"),
    "CARD002": Decimal("0.90"),
    "CARD003": Decimal("0.45"),
}


# Fictional customer-specific requirements.
CUSTOMER_REQUIREMENTS = {
    "max_annual_fee": Decimal("50"),
    "min_eligibility": Decimal("0.70"),
}


def evaluate_business_rules(
    recommendation: Recommendation,
    requirements: dict,
) -> dict:
    """
    Compare a recommendation against trusted data
    and the customer's requirements.

    Input must already be schema-valid.
    """

    violations = []

    product_id = recommendation["product_id"]

    # Retrieve trusted product information.
    product = PRODUCT_CATALOGUE.get(product_id)

    # An unknown product cannot be recommended.
    if product is None:

        return {
            "passed": False,
            "violations": ["unknown_product"],
        }

    # Retrieve the trusted eligibility probability.
    eligibility = ELIGIBILITY.get(product_id)

    # Do not invent eligibility information.
    if eligibility is None:

        return {
            "passed": False,
            "violations": ["missing_eligibility_data"],
        }

    # Convert AI-generated numbers to Decimal.
    actual_apr = Decimal(str(recommendation["apr"]))

    actual_fee = Decimal(
        str(recommendation["annual_fee"])
    )

    actual_eligibility = Decimal(
        str(recommendation["eligibility_probability"])
    )

    # Check factual consistency with trusted data.
    if actual_apr != product["apr"]:
        violations.append("incorrect_apr")

    if actual_fee != product["annual_fee"]:
        violations.append("incorrect_annual_fee")

    if actual_eligibility != eligibility:
        violations.append("incorrect_eligibility")

    # Apply customer constraints using trusted values.
    if product["annual_fee"] > requirements["max_annual_fee"]:
        violations.append("annual_fee_exceeds_limit")

    if eligibility < requirements["min_eligibility"]:
        violations.append("eligibility_below_threshold")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
    }


def main() -> None:
    """Evaluate five hypothetical recommendations."""

    cases: list[BusinessRuleCase] = [
        {
            "id": "BR001",
            "recommendation": {
                "product_id": "CARD001",
                "apr": 24.9,
                "annual_fee": 0,
                "eligibility_probability": 0.85,
            },
        },
        {
            "id": "BR002",
            "recommendation": {
                "product_id": "CARD999",
                "apr": 19.9,
                "annual_fee": 0,
                "eligibility_probability": 0.99,
            },
        },
        {
            "id": "BR003",
            "recommendation": {
                "product_id": "CARD001",
                "apr": 9.9,
                "annual_fee": 0,
                "eligibility_probability": 0.85,
            },
        },
        {
            "id": "BR004",
            "recommendation": {
                "product_id": "CARD002",
                "apr": 29.9,
                "annual_fee": 0,
                "eligibility_probability": 0.90,
            },
        },
        {
            "id": "BR005",
            "recommendation": {
                "product_id": "CARD003",
                "apr": 34.9,
                "annual_fee": 0,
                "eligibility_probability": 0.95,
            },
        },
    ]

    passed_count = 0

    for case in cases:

        result = evaluate_business_rules(
            case["recommendation"],
            CUSTOMER_REQUIREMENTS,
        )

        status = "PASS" if result["passed"] else "FAIL"

        passed_count += int(result["passed"])

        print(f"\nCase: {case['id']}")
        print(f"Result: {status}")

        for violation in result["violations"]:
            print(f"Violation: {violation}")

    print("\nEVALUATION SUMMARY")
    print(f"Passed: {passed_count}/{len(cases)}")
    print(f"Pass rate: {passed_count / len(cases):.1%}")


if __name__ == "__main__":
    main()
