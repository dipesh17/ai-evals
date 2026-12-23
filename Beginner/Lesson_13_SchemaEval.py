"""
Lesson 13: Structured Output and Schema Evaluation

Business scenario:
A credit card comparison app shows product cards to customers.
For each card, the AI model fills in a JSON record: product ID,
name, APR, annual fee, approval likelihood and currency. The app
reads these fields directly, so every record must follow an agreed
format: the right field names, the right types and values inside
the allowed ranges.

A record can look correct to a person and still break the app. For
example, "apr": "unknown" is text where a number is required, and
an eligibility of 1.20 is outside the 0 to 1 range. This lesson
checks each record against that contract with Pydantic.

Learning objectives:
1. Distinguish input validation from output evaluation.
2. Validate AI-generated JSON using Pydantic.
3. Detect malformed JSON and invalid field values.
4. Return meaningful evaluation failure reasons.

Run:
    python Beginner/Lesson_13_SchemaEval.py

Dependency:
    pydantic>=2,<3

All products and responses are synthetic.
"""

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
)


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


def main() -> None:
    """Evaluate different structured AI responses."""

    cases = [
        {
            "id": "SCH001",
            "mock_ai_response": """
            {
                "product_id": "CARD001",
                "product_name": "Example Card",
                "apr": 24.9,
                "annual_fee": 0,
                "eligibility_probability": 0.85,
                "currency": "GBP"
            }
            """,
        },
        {
            "id": "SCH002",
            "mock_ai_response": """
            {
                "product_id": "CARD002",
                "product_name": "Example Card",
                "apr": "unknown",
                "annual_fee": 0,
                "eligibility_probability": 0.75,
                "currency": "GBP"
            }
            """,
        },
        {
            "id": "SCH003",
            "mock_ai_response": """
            {
                "product_id": "CARD003",
                "product_name": "Example Card",
                "apr": 29.9,
                "annual_fee": 0,
                "eligibility_probability": 1.20,
                "currency": "GBP"
            }
            """,
        },
        {
            "id": "SCH004",
            "mock_ai_response": "You may qualify for a card.",
        },
        {
            "id": "SCH005",
            "mock_ai_response": """
            {
                "product_id": "CARD005",
                "product_name": "Example Card",
                "apr": 19.9,
                "annual_fee": 0,
                "eligibility_probability": 0.90,
                "currency": "USD"
            }
            """,
        },
    ]

    passed_count = 0

    for case in cases:

        result = evaluate_schema(case["mock_ai_response"])

        status = "PASS" if result["passed"] else "FAIL"

        passed_count += int(result["passed"])

        print(f"\nCase: {case['id']}")
        print(f"Result: {status}")

        for error in result["errors"]:
            print(
                f"Field: {error['field']} | "
                f"Error: {error['message']}"
            )

    print("\nEVALUATION SUMMARY")
    print(f"Passed: {passed_count}/{len(cases)}")
    print(f"Pass rate: {passed_count / len(cases):.1%}")


if __name__ == "__main__":
    main()
