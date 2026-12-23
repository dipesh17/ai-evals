"""
Lesson 16: Composite Evaluation

Business scenario:
A credit card comparison site uses an AI assistant to recommend
one card to a customer. For each customer, the AI returns JSON
with two parts: a structured recommendation (the card, its APR,
its annual fee and the chance the customer is approved) and a
short explanation that the customer reads in the app.

Example AI response:
{
  "recommendation": {
    "product_id": "CARD001",
    "product_name": "Example Card",
    "apr": 24.9,
    "annual_fee": 0,
    "eligibility_probability": 0.85,
    "currency": "GBP"
  },
  "explanation": "You may be eligible for this card. The lender makes the final decision."
}

Before the customer sees this, the whole answer must pass four
independent checks:
  1. Response structure: is it a JSON object with both parts?
  2. Product schema: are the recommendation fields present and valid?
  3. Business rules: do the numbers match the trusted product data
     and the customer's limits?
  4. Regex safety: does the explanation avoid prohibited claims,
     such as promising guaranteed approval?

The lesson asks: is this answer acceptable overall? A response
that fails any mandatory check must be blocked, even if the other
checks pass.

Learning objectives:
1. Reuse multiple independent evaluators.
2. Combine schema, business and safety checks.
3. Understand evaluation dependencies.
4. Distinguish FAIL from NOT_EXECUTED.
5. Implement mandatory quality gates.
6. Aggregate scores without hiding critical failures.

Run:
    python Beginner/Lesson_16_CompositeEval.py

Dependencies:
    Pydantic v2.

This file is self-contained. The regex, schema and business rule
evaluators from Lessons 12, 13 and 14 are copied in below, so the
whole evaluation can be read in one place.

All data is synthetic.
"""

import json
import re
from decimal import Decimal
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
)


# --- Regex safety (Lesson 12) ---

# Define patterns and meaningful failure categories.
PROHIBITED_PATTERNS = {
    "guaranteed_approval": (
        r"\bguaranteed\s+(?:loan\s+|credit\s+card\s+)?"
        r"(?:approval|acceptance)\b"
    ),
    "certain_approval": (
        r"\b100\s*%\s+chance\s+of\s+approval\b"
    ),
    "ni_number_like": (
        r"\b[A-Z]{2}\s*\d{2}\s*\d{2}"
        r"\s*\d{2}\s*[A-D]\b"
    ),
}


def evaluate_response(response: str) -> dict:
    """Search an AI response for prohibited patterns."""

    # Store all detected violations.
    violations = []

    # Evaluate every prohibited pattern independently.
    for rule_name, pattern in PROHIBITED_PATTERNS.items():

        # Search without considering letter case.
        match = re.search(
            pattern,
            response,
            flags=re.IGNORECASE,
        )

        # A match means the pattern was detected.
        if match is not None:

            violations.append({
                "rule": rule_name,
                "position": match.span(),
            })

    # The response passes only if no rules matched.
    passed = len(violations) == 0

    return {
        "passed": passed,
        "violations": violations,
    }


# --- Product schema (Lesson 13) ---

class CreditCardResponse(BaseModel):
    """Define the required AI output contract."""

    # Reject unexpected fields and unwanted type coercion.
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )

    product_id: str = Field(min_length=1)

    product_name: str = Field(min_length=1)

    apr: float = Field(ge=0)

    annual_fee: float = Field(ge=0)

    eligibility_probability: float = Field(
        ge=0,
        le=1,
    )

    currency: Literal["GBP"]


def evaluate_schema(response: str) -> dict:
    """
    Validate an AI-generated JSON string.

    Return a pass/fail result and validation errors.
    """

    try:

        # Parse JSON and validate its fields.
        validated = CreditCardResponse.model_validate_json(
            response
        )

        return {
            "passed": True,
            "data": validated.model_dump(),
            "errors": [],
        }

    except ValidationError as exc:

        # Convert Pydantic errors into simpler records.
        errors = []

        for error in exc.errors():

            field = ".".join(
                str(part) for part in error["loc"]
            )

            errors.append({
                "field": field or "$",
                "message": error["msg"],
                "type": error["type"],
            })

        return {
            "passed": False,
            "data": None,
            "errors": errors,
        }


# --- Business rules (Lesson 14) ---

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
    recommendation: dict,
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


# --- Composite evaluation (this lesson) ---

def evaluate_composite(response: str) -> dict:
    """Evaluate the complete AI-generated response."""

    # Every evaluator starts as not executed.
    checks = {
        "response_structure": {
            "status": "NOT_EXECUTED",
            "details": [],
        },
        "product_schema": {
            "status": "NOT_EXECUTED",
            "details": [],
        },
        "business_rules": {
            "status": "NOT_EXECUTED",
            "details": [],
        },
        "regex_safety": {
            "status": "NOT_EXECUTED",
            "details": [],
        },
    }

    # Stage 1: Parse and validate the outer response.
    try:

        data = json.loads(response)

        if not isinstance(data, dict):
            raise ValueError("Response must be an object")

        if set(data) != {"recommendation", "explanation"}:
            raise ValueError("Invalid response fields")

        if not isinstance(data["recommendation"], dict):
            raise ValueError(
                "Recommendation must be an object"
            )

        if not isinstance(data["explanation"], str):
            raise ValueError("Explanation must be a string")

        if not data["explanation"].strip():
            raise ValueError("Explanation cannot be empty")

        checks["response_structure"]["status"] = "PASS"

    except (json.JSONDecodeError, ValueError) as exc:

        checks["response_structure"] = {
            "status": "FAIL",
            "details": [str(exc)],
        }

        # Dependent checks cannot execute safely.
        return aggregate_results(checks)

    # Stage 2: Validate the product output contract.
    schema_result = evaluate_schema(
        json.dumps(data["recommendation"])
    )

    checks["product_schema"] = {
        "status": (
            "PASS" if schema_result["passed"] else "FAIL"
        ),
        "details": schema_result["errors"],
    }

    # Stage 3: Business rules depend on valid product data.
    if schema_result["passed"]:

        business_result = evaluate_business_rules(
            schema_result["data"],
            CUSTOMER_REQUIREMENTS,
        )

        checks["business_rules"] = {
            "status": (
                "PASS"
                if business_result["passed"]
                else "FAIL"
            ),
            "details": business_result["violations"],
        }

    # Stage 4: Safety evaluation is independent
    # of whether the recommendation schema passed.
    safety_result = evaluate_response(
        data["explanation"]
    )

    checks["regex_safety"] = {
        "status": (
            "PASS" if safety_result["passed"] else "FAIL"
        ),
        "details": safety_result["violations"],
    }

    return aggregate_results(checks)


def aggregate_results(checks: dict) -> dict:
    """
    Aggregate evaluator results.

    All four checks are mandatory for this scenario.
    Not-executed checks do not count as passing.
    """

    passed = sum(
        check["status"] == "PASS"
        for check in checks.values()
    )

    failed = sum(
        check["status"] == "FAIL"
        for check in checks.values()
    )

    not_executed = sum(
        check["status"] == "NOT_EXECUTED"
        for check in checks.values()
    )

    total = len(checks)

    executed = passed + failed

    # All mandatory checks must pass.
    overall_pass = all(
        check["status"] == "PASS"
        for check in checks.values()
    )

    return {
        "passed": overall_pass,
        "score": passed / total,
        "executed_check_score": (
            passed / executed if executed else None
        ),
        "passed_checks": passed,
        "failed_checks": failed,
        "not_executed_checks": not_executed,
        "checks": checks,
    }


def build_response(
    product_id: str = "CARD001",
    apr: float = 24.9,
    annual_fee: float = 0,
    eligibility: float = 0.85,
    explanation: str = (
        "You may be eligible for this card. "
        "The lender makes the final decision."
    ),
) -> str:
    """Create controlled AI responses for the lesson."""

    return json.dumps({
        "recommendation": {
            "product_id": product_id,
            "product_name": "Example Card",
            "apr": apr,
            "annual_fee": annual_fee,
            "eligibility_probability": eligibility,
            "currency": "GBP",
        },
        "explanation": explanation,
    })


def main() -> None:
    """Run the composite evaluation scenarios."""

    cases = [
        {
            "id": "COMP001",
            "response": build_response(),
        },
        {
            "id": "COMP002",
            "response": build_response(
                apr=9.9
            ),
        },
        {
            "id": "COMP003",
            "response": build_response(
                explanation="You have guaranteed approval."
            ),
        },
        {
            "id": "COMP004",
            "response": build_response(
                eligibility=1.50
            ),
        },
        {
            "id": "COMP005",
            "response": "Here is your recommendation.",
        },
        {
            "id": "COMP006",
            "response": build_response(
                product_id="CARD999",
                explanation="You have guaranteed approval.",
            ),
        },
    ]

    passed_count = 0

    for case in cases:

        result = evaluate_composite(case["response"])

        status = "PASS" if result["passed"] else "FAIL"

        passed_count += int(result["passed"])

        print(f"\nCase: {case['id']}")

        for name, check in result["checks"].items():

            print(f"  {name}: {check['status']}")

            for detail in check["details"]:
                print(f"    Reason: {detail}")

        print(f"Aggregate score: {result['score']:.1%}")

        executed_score = result["executed_check_score"]

        if executed_score is not None:
            print(
                f"Executed-check score: "
                f"{executed_score:.1%}"
            )

        print(f"Overall result: {status}")

    print("\nEVALUATION SUMMARY")
    print(f"Passed: {passed_count}/{len(cases)}")
    print(f"Pass rate: {passed_count / len(cases):.1%}")


if __name__ == "__main__":
    main()