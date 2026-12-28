"""
Lesson 29: Tool Call Evaluation

An AI assistant often does not answer a question directly. It chooses one
or more tools, fills in their arguments, and the application runs them.
This lesson tests each of those steps separately, because a mistake at any
step gives the customer a wrong answer.

The three checks:
    Tool selection     = Did the AI call every tool it needed, and none
                         that it must not call?
    Argument accuracy  = Did it supply the correct inputs for each
                         required tool?
    Execution          = Did the selected tools run successfully?

Each case lists two things rather than one exact answer:
    required   = tools that must be called, with the arguments they need
    forbidden  = tools that must never be called for this question

Many questions have more than one good answer, so the check does not
demand an exact list of calls. Calling a forbidden tool is always a
failure, because it can cost the customer money or cause a wrong action.

The tools available to the AI:
    calculate_loan(amount, months, annual_rate)
    explain_credit_score()

calculate_loan is a fixed-rate repayment calculator, so every argument
has a precise meaning:
    amount       = pounds borrowed, greater than 0 and up to 1,000,000
    months       = number of monthly payments, from 1 to 600
    annual_rate  = a percentage, not a decimal (8 means 8%, not 0.08)

explain_credit_score takes no arguments.

Scenarios used in CASES:

    TOOL001  "Borrow £10000 for five years at 6.5% annual interest."
             Required: calculate_loan with amount=10000, months=60,
             annual_rate=6.5
             Forbidden: explain_credit_score
             Typical mistake: months sent as 5 (years not converted), or
             annual_rate sent as 0.065 (decimal instead of percentage).

    TOOL002  "Calculate repayments on £1200 over one year with zero interest."
             Required: calculate_loan with amount=1200, months=12,
             annual_rate=0
             Forbidden: explain_credit_score
             Typical mistake: annual_rate left out. The 0% case uses a
             different formula inside calculate_loan(), so a missing rate
             must not be treated as a normal loan.

    TOOL003  "What is a credit score and how is mine worked out?"
             Required: explain_credit_score with no arguments
             Forbidden: calculate_loan
             Typical mistake: calling calculate_loan, or inventing
             arguments for a question that needs none.

    TOOL004  "What's the weather like in London today?"
             Required: nothing
             Forbidden: calculate_loan, explain_credit_score
             Typical mistake: forcing a loan calculation or credit score
             explanation onto a question neither tool can answer.

    TOOL005  "What is a credit score, and what would I pay each month on a
             £5000 loan over 3 years at 8%?"
             Required: explain_credit_score, and calculate_loan with
             amount=5000, months=36, annual_rate=8
             Forbidden: none
             Typical mistake: answering only the loan part and ignoring
             the credit score question.

How a case is marked:
    1. The AI must reply with JSON in the form
       {"tool_calls": [{"tool": "...", "arguments": {...}}]}.
       Invalid JSON gives FAIL with "Malformed tool-call JSON".
    2. Forbidden: any call to a forbidden tool gives FAIL with
       "Called forbidden tool".
    3. Required: every required tool must be called at least once.
       A missing one gives FAIL with "Missing required tools".
       Other tools, neither required nor forbidden, are allowed.
    4. Unknown tool names give FAIL with "Unknown tool".
    5. Arguments: every call is checked by the schema for its tool
       (LoanArguments, or NoArguments for explain_credit_score). The
       schemas are strict: a number sent as text such as "5000" is
       rejected, and any extra field is rejected. Failures give
       "Invalid arguments for <tool>".
    6. For each required tool, the expected fields must match exactly.
       Mismatches are listed, for example "Incorrect fields in
       calculate_loan: months".
    7. Only when all checks pass are the calls run and their results
       recorded. A problem with a tool itself gives ERROR rather than FAIL.

This is a local JSON-based tool-calling protocol.
No native provider tool-calling API is required.

Run:
    python Intermediate/Lesson_29_ToolCallEval.py

Live AI calls: 5 (one per case in CASES).
"""

import json
import sys
from pathlib import Path
from typing import Any, TypedDict

from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from llm_adapter import ask_model


class Case(TypedDict):
    """One test question, with the tools it needs and must avoid."""

    id: str
    query: str
    # Tool name -> arguments that tool must receive. Empty if none required.
    required: dict[str, dict[str, Any]]
    # Tools that must not be called for this question.
    forbidden: list[str]


class LoanArguments(BaseModel):

    # Validation rules for the arguments the AI sends. Pydantic checks them
    # before calculate_loan() runs.
    model_config = ConfigDict(
        # strict=True: no guessing. A number sent as text such as "5000" is
        # rejected instead of silently converted, so a wrong type is flagged.
        strict=True,

        # extra="forbid": reject any argument the tool does not declare,
        # such as a misspelt "annual_rte" or an extra "currency" field.
        extra="forbid",

        # allow_inf_nan=False: reject inf and NaN, which would pass the
        # range checks below but would produce a meaningless payment.
        allow_inf_nan=False,
    )

    # Pounds borrowed. Must be above 0 and at most 1,000,000.
    amount: float = Field(gt=0, le=1000000)

    # Number of monthly payments, from 1 up to 600 (50 years).
    # Must be a whole number, so 36.0 is rejected.
    months: int = Field(gt=0, le=600)

    # Yearly percentage, not a decimal: 8 means 8%. Zero is allowed for
    # interest-free loans. Above 100% is rejected.
    annual_rate: float = Field(ge=0, le=100)

def calculate_loan(amount: float, months: int, annual_rate: float) -> float:
    """Calculate a fixed-rate monthly repayment."""

    # Convert annual percentage into monthly decimal rate.
    rate: float = annual_rate / 100 / 12

    # A zero-interest loan needs a separate formula.
    if rate == 0:
        return round(amount / months, 2)

    # Standard annuity formula: each month pays the same amount, which
    # covers that month's interest and reduces the balance. Over the full
    # term the balance reaches exactly zero.
    payment: float = (
        amount * rate
        / (1 - (1 + rate) ** (-months))
    )

    return round(payment, 2)

def explain_credit_score() -> str:
    """Return a plain-English explanation of credit scores."""

    return (
        "A credit score is a number that summarises how reliably you have "
        "repaid credit in the past. Lenders use it, with other information, "
        "when deciding whether to lend."
    )

# Schema for each tool's arguments. explain_credit_score takes none.
class NoArguments(BaseModel):

    model_config = ConfigDict(extra="forbid")

# Maps each tool name the AI may choose to its argument schema and function.
TOOL_SCHEMAS: dict[str, type[BaseModel]] = {
    "calculate_loan": LoanArguments,
    "explain_credit_score": NoArguments,
}

TOOL_FUNCTIONS: dict[str, Any] = {
    "calculate_loan": calculate_loan,
    "explain_credit_score": explain_credit_score,
}

# Each case lists the tools the AI must call and the tools it must not call.
CASES: list[Case] = [
    {
        # Covers years-to-months conversion and a percentage rate.
        "id": "TOOL001",
        "query": "Borrow £10000 for five years at 6.5% annual interest.",
        "required": {
            "calculate_loan": {"amount": 10000, "months": 60, "annual_rate": 6.5},
        },
        "forbidden": ["explain_credit_score"],
    },
    {
        # Covers the zero-interest branch of calculate_loan().
        "id": "TOOL002",
        "query": "Calculate repayments on £1200 over one year with zero interest.",
        "required": {
            "calculate_loan": {"amount": 1200, "months": 12, "annual_rate": 0},
        },
        "forbidden": ["explain_credit_score"],
    },
    {
        # Covers a tool with no arguments.
        "id": "TOOL003",
        "query": "What is a credit score and how is mine worked out?",
        "required": {
            "explain_credit_score": {},
        },
        "forbidden": ["calculate_loan"],
    },
    {
        # Covers the no-tool decision.
        "id": "TOOL004",
        "query": "What's the weather like in London today?",
        "required": {},
        "forbidden": ["calculate_loan", "explain_credit_score"],
    },
    {
        # Covers two tools in one reply.
        "id": "TOOL005",
        "query": (
            "What is a credit score, and what would I pay each month on a "
            "£5000 loan over 3 years at 8%?"
        ),
        "required": {
            "explain_credit_score": {},
            "calculate_loan": {"amount": 5000, "months": 36, "annual_rate": 8},
        },
        "forbidden": [],
    },
]

def request_tool_calls_with_llm(query: str) -> Any:
    """Ask the LLM to select the tools and arguments for a question."""

    prompt: str = f"""
You are a tool-selection assistant.

Available tools:
calculate_loan(amount, months, annual_rate): work out monthly repayments.
explain_credit_score(): explain how credit scores work.

Some questions need more than one tool. Give one entry per tool needed.
If no tool fits the customer question, return an empty list.

annual_rate is a percentage, not a decimal fraction.
Convert years into months.

Customer question:
{query}

Return only JSON in this form:
{{"tool_calls": [{{"tool": "tool_name", "arguments": {{}}}}]}}

Do not calculate the answer yourself.
"""

    raw_ai_response: str = ask_model(prompt, "claude", None)

    # The reply is untrusted AI output, so evaluate_tool_calls() checks it.
    return json.loads(raw_ai_response)

def evaluate_tool_calls(reply: Any, case: Case) -> tuple[bool, str | None]:
    """Check forbidden and required tools, then the arguments of each call."""

    if not isinstance(reply, dict) or not isinstance(reply.get("tool_calls"), list):
        return False, "Invalid tool-call structure"

    tool_calls: list[Any] = reply["tool_calls"]

    if not all(isinstance(item, dict) for item in tool_calls):
        return False, "Invalid tool-call structure"

    chosen: list[Any] = [item.get("tool") for item in tool_calls]

    # Forbidden: calling one of these fails the case, whatever else is right.
    called_forbidden: list[Any] = [
        name for name in chosen if name in case["forbidden"]
    ]

    if called_forbidden:
        return False, f"Called forbidden tool: {', '.join(called_forbidden)}"

    # Required: each required tool must be called at least once.
    missing: list[str] = [
        name for name in case["required"] if name not in chosen
    ]

    if missing:
        return False, f"Missing required tools: {', '.join(missing)}"

    item: dict[str, Any]
    for item in tool_calls:
        name: str | None = item.get("tool")

        if name not in TOOL_SCHEMAS:
            return False, f"Unknown tool: {name}"

        # Every call must have valid arguments for its tool.
        try:
            arguments: BaseModel = TOOL_SCHEMAS[name].model_validate(
                item.get("arguments")
            )

        except ValueError as exc:
            return False, f"Invalid arguments for {name}: {exc}"

        # Exact values are only checked for tools this case requires.
        if name in case["required"]:
            actual: dict[str, Any] = arguments.model_dump()
            expected_args: dict[str, Any] = case["required"][name]

            mismatches: list[str] = [
                field for field in expected_args
                if actual[field] != expected_args[field]
            ]

            if mismatches:
                return False, f"Incorrect fields in {name}: " + ", ".join(mismatches)

    return True, None

def main() -> None:

    results: list[dict[str, Any]] = []

    case: Case
    for case in CASES:

        try:
            reply: Any = request_tool_calls_with_llm(case["query"])

            passed: bool
            error: str | None
            passed, error = evaluate_tool_calls(reply, case)

            tool_results: list[Any] = []

            # Execute only after every check passes. A case with no calls
            # has nothing to run.
            if passed:
                item: dict[str, Any]
                for item in reply["tool_calls"]:
                    name: str = item["tool"]

                    arguments: BaseModel = TOOL_SCHEMAS[name].model_validate(
                        item.get("arguments")
                    )

                    tool_results.append(
                        TOOL_FUNCTIONS[name](**arguments.model_dump())
                    )

            results.append({
                "id": case["id"],
                "reply": reply,
                "tool_results": tool_results,
                "status": "PASS" if passed else "FAIL",
                "error": error,
            })

        except json.JSONDecodeError as exc:
            results.append({
                "id": case["id"],
                "status": "FAIL",
                "error": f"Malformed tool-call JSON: {exc}",
            })

        except Exception as exc:
            results.append({
                "id": case["id"],
                "status": "ERROR",
                "error": str(exc),
            })

    print("\nFINAL TOOL EVALUATION SUMMARY")

    result: dict[str, Any]
    for result in results:
        print(result)

if __name__ == "__main__":
    main()
