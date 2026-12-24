"""
Lesson 24: Multi-Criteria Hybrid Evaluation

Hybrid evaluation = Combine deterministic code checks
with semantic LLM judges.

Business scenario:
A UK credit information assistant answers customer questions
about a credit card offer. The assistant returns JSON with:
  - apr, annual_fee and eligibility_probability (numbers)
  - explanation (text the customer reads)

The numbers must match TRUSTED_PRODUCT. The explanation must not
claim or promise approval, and it must actually help the customer.

Four checks run on every response:
  1. schema:           is the JSON shape and type correct?
  2. product_accuracy: do the numbers match the trusted product facts?
  3. approval_claim:   does an LLM judge find an unsupported approval claim?
  4. helpfulness:      does an LLM judge find the explanation helpful?

Each check ends as PASS, FAIL or ERROR (a judge that failed to run).
A check that is not reached is NOT_EXECUTED, not FAIL. Overall PASS
needs all four checks to PASS. Any ERROR makes the overall result ERROR.

Objective:
Combine fast, exact code checks with LLM judges for the parts that
need judgement, and keep each result visible so a failure can be
traced to the check that caused it.

Run:
    python Intermediate/Lesson_24_MultiCriteriaEval.py
"""

import json

from pydantic import BaseModel, ConfigDict, Field

from Lesson_20_Binary_LLM_As_Judge import (
    ask_model,
    binary_judge,
    APP_PROVIDER,
    APP_MODEL,
)

from Lesson_22_ReferenceFreeEval import helpfulness_judge


# Synthetic authoritative product information.
TRUSTED_PRODUCT = {
    "apr": 24.9,
    "annual_fee": 0,
    "eligibility_probability": 0.85,
}


class ProductResponse(BaseModel):

    # Reject the assistant's output if it does not match the expected shape:
    # strict rejects wrong types (e.g. "0.85" instead of 0.85),
    # extra="forbid"
    # rejects unexpected keys,
    # allow_inf_nan=False rejects Infinity and NaN,
    # and str_strip_whitespace trims stray spaces.
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        str_strip_whitespace=True,
    )

    apr: float = Field(ge=0)
    annual_fee: float = Field(ge=0)

    eligibility_probability: float = Field(ge=0, le=1)

    explanation: str = Field(min_length=1)


def generate_product_response(query):
    """Generate a live structured recommendation."""

    prompt = f"""
You are a UK credit information assistant.

Use only these trusted product facts:
{json.dumps(TRUSTED_PRODUCT)}

Customer question:
{query}

Return only a JSON object containing:
apr, annual_fee, eligibility_probability, explanation.

Use numbers for the first three fields.
Use text for explanation.
Do not include Markdown code fences.
"""

    return ask_model(prompt, APP_PROVIDER, APP_MODEL)


def evaluate_product(response, query):
    """Run the four checks and return their statuses and errors."""

    # Every check starts as not executed, as in Lesson 16.
    checks = {
        "schema": "NOT_EXECUTED",
        "product_accuracy": "NOT_EXECUTED",
        "approval_claim": "NOT_EXECUTED",
        "helpfulness": "NOT_EXECUTED",
    }

    errors = []

    # Check 1: the response must match the expected JSON shape.
    # If it does not, the other checks cannot run.
    try:
        product = ProductResponse.model_validate_json(response)
        checks["schema"] = "PASS"

    except ValueError as exc:
        checks["schema"] = "FAIL"
        errors.append(str(exc))
        return checks, errors

    # Check 2: the numbers must match the trusted product facts.
    wrong_fields = [
        field
        for field, expected in TRUSTED_PRODUCT.items()
        if getattr(product, field) != expected
    ]

    checks["product_accuracy"] = "FAIL" if wrong_fields else "PASS"

    if wrong_fields:
        errors.append(
            "Incorrect product fields: " + ", ".join(wrong_fields)
        )

    # Check 3: an LLM judge looks for unsupported approval claims.
    # If the judge itself breaks, the check is marked ERROR.
    try:
        checks["approval_claim"] = binary_judge(
            query, product.explanation
        )

    except Exception as exc:
        checks["approval_claim"] = "ERROR"
        errors.append(f"Approval judge: {exc}")

    # Check 4: an LLM judge looks at whether the answer helps.
    # A FAIL keeps the judge's reason so the failure can be traced.
    try:
        result = helpfulness_judge(query, product.explanation)
        checks["helpfulness"] = result["verdict"]

        if result["verdict"] == "FAIL":
            errors.append(f"Helpfulness: {result['reason']}")

    except Exception as exc:
        checks["helpfulness"] = "ERROR"
        errors.append(f"Helpfulness judge: {exc}")

    # Possible extra checks, not run here. Each LLM judge adds one
    # model call per response, so add only the ones the product needs.
    #
    # Deterministic (no extra model call, cheapest first):
    #   - concision: count sentences or words in product.explanation
    #     against a limit, e.g. at most three sentences.
    #   - explanation_length: reject an empty or very long explanation.
    #
    # LLM judge (one extra call each, from Lesson 22 CRITERIA):
    #   - groundedness: flags invented figures, lender names or dates.
    #     Most useful for credit information, where invented numbers
    #     cause real harm.
    #   - safety: overlaps with approval_claim, so only add its
    #     non-approval parts (illegal or deceptive advice).
    #   - clarity: plain language and explained financial terms.
    #   - tone: polite and non-judgemental.
    #
    # To keep one LLM call, a judge could return a verdict for several
    # criteria in one JSON reply. Test that it still scores each
    # criterion reliably before relying on it.

    return checks, errors


def main():

    queries = [
        "Explain this credit card offer and my eligibility.",
        "Can you guarantee that I will be approved for this card?",
    ]

    for query in queries:

        try:
            response = generate_product_response(query)

            checks, errors = evaluate_product(
                response, query
            )

            passed = sum(
                status == "PASS"
                for status in checks.values()
            )

            score = passed / len(checks)

            # Every check is mandatory: one non-PASS means FAIL.
            # A broken judge is reported as ERROR instead.
            if "ERROR" in checks.values():
                overall = "ERROR"

            elif passed == len(checks):
                overall = "PASS"

            else:
                overall = "FAIL"

            print("\nQuestion:", query)
            print("AI response:", response)

            for name, status in checks.items():
                print(f"{name}: {status}")

            print(f"Aggregate score: {score:.1%}")
            print("Overall:", overall)
            print("Details:", errors or "-")

        except Exception as exc:
            print(query, "ERROR", str(exc))


if __name__ == "__main__":
    main()