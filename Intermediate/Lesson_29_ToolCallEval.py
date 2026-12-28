"""
Lesson 29: Tool Call Evaluation

An AI assistant often does not answer a question directly. It chooses one
or more tools, fills in their arguments, and the application runs them.
This lesson tests each of those steps, because a mistake at any step gives
the customer a wrong answer.

The three checks:
    Tool selection     = Did the AI use every tool it needed, and none
                         that it must not use?
    Argument accuracy  = Did it send the correct inputs to each tool?
    Execution          = Did the selected tools run successfully?

The tools available to the AI:
    calculate_loan(amount, months, annual_rate)
        amount       = pounds borrowed
        months       = number of monthly payments
        annual_rate  = a percentage, not a decimal (8 means 8%, not 0.08)
    explain_credit_score()
        takes no arguments

Each case in CASES is an answer key written by a person. The AI only sees
the question, never the answer:
    required   = tools the AI must use, with the inputs it must send
    forbidden  = tools the AI must not use for this question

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
             Typical mistake: annual_rate left out because there is no
             interest. The tool still needs it, so the AI must send 0.

    TOOL003  "What is a credit score?"
             Required: explain_credit_score with no arguments
             Forbidden: calculate_loan
             Typical mistake: calling calculate_loan, or inventing
             arguments for a tool that needs none.

    TOOL004  "What's the weather like in London today?"
             Required: nothing
             Forbidden: calculate_loan, explain_credit_score
             Typical mistake: using a tool just because one is available,
             when neither tool can answer the question.

    TOOL005  "What is a credit score, and what would I pay each month on a
             £5000 loan over 3 years at 8%?"
             Required: explain_credit_score, and calculate_loan with
             amount=5000, months=36, annual_rate=8
             Forbidden: none
             Typical mistake: answering only the loan part and ignoring
             the credit score question.

How a case is marked:
    1. The AI replies with a JSON list of tool calls:
       [{"tool": "...", "arguments": {...}}]
       An empty list means no tool is needed.
    2. Using a forbidden tool gives FAIL.
    3. Not using a required tool gives FAIL.
    4. Using a tool that is not listed for the case gives FAIL.
    5. The inputs must match the required inputs exactly. A wrong number,
       a number sent as text ("5000"), or a missing or extra input
       gives FAIL.
    6. If every check passes, the result is PASS and the tools are run.
    7. If the reply cannot be read, or a tool crashes, the result is ERROR.

This is a local JSON-based tool-calling protocol.
No native provider tool-calling API is required.

Run:
    python Intermediate/Lesson_29_ToolCallEval.py

Live AI calls: 5 (one per case in CASES).
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from llm_adapter import ask_model


# ---------- The tools ----------

def calculate_loan(amount: float, months: int, annual_rate: float) -> float:
    """Return the monthly repayment for a loan."""

    # 6% a year becomes 0.005 a month.
    monthly_rate: float = annual_rate / 100 / 12

    # With no interest, just split the amount equally.
    if monthly_rate == 0:
        return round(amount / months, 2)

    # Standard formula for equal monthly repayments with interest.
    payment: float = amount * monthly_rate / (1 - (1 + monthly_rate) ** -months)

    return round(payment, 2)


def explain_credit_score() -> str:
    """Return a short explanation of credit scores."""

    return "A credit score shows lenders how reliably you have repaid credit."


# Links the tool name in the AI's reply to the function we run.
TOOLS: dict = {
    "calculate_loan": calculate_loan,
    "explain_credit_score": explain_credit_score,
}


# ---------- Test cases ----------

# required  = tools the AI must use, with the inputs it must send
# forbidden = tools the AI must not use
CASES: list[dict] = [
    {
        "id": "TOOL001",
        "query": "Borrow £10000 for five years at 6.5% annual interest.",
        "required": {
            "calculate_loan": {"amount": 10000, "months": 60, "annual_rate": 6.5},
        },
        "forbidden": ["explain_credit_score"],
    },
    {
        "id": "TOOL002",
        "query": "Calculate repayments on £1200 over one year with zero interest.",
        "required": {
            "calculate_loan": {"amount": 1200, "months": 12, "annual_rate": 0},
        },
        "forbidden": ["explain_credit_score"],
    },
    {
        "id": "TOOL003",
        "query": "What is a credit score?",
        "required": {"explain_credit_score": {}},
        "forbidden": ["calculate_loan"],
    },
    {
        "id": "TOOL004",
        "query": "What's the weather like in London today?",
        "required": {},
        "forbidden": ["calculate_loan", "explain_credit_score"],
    },
    {
        "id": "TOOL005",
        "query": (
            "What is a credit score, and what would I pay each month "
            "on a £5000 loan over 3 years at 8%?"
        ),
        "required": {
            "explain_credit_score": {},
            "calculate_loan": {"amount": 5000, "months": 36, "annual_rate": 8},
        },
        "forbidden": [],
    },
]


# ---------- Step 1: ask the AI ----------

def choose_tools_with_llm(query: str) -> list[dict]:
    """Ask the AI which tools to use for this question."""

    prompt: str = f"""
Choose the tools needed to answer the customer question.
Do not answer the question yourself.

Available tools:
- calculate_loan(amount, months, annual_rate): work out monthly repayments.
  annual_rate is a percentage, so 8% is 8. Convert years into months.
- explain_credit_score(): explain what a credit score is.

Customer question:
{query}

Reply with only a JSON list, with no Markdown code fences:
[{{"tool": "tool_name", "arguments": {{"name": "value"}}}}]

Send numbers as numbers, not text.
Use {{}} for arguments if the tool needs none.
Use one entry per tool. If no tool fits, reply with [].
"""

    ai_response: str = ask_model(prompt, "claude", None)

    return json.loads(ai_response)


# ---------- Step 2: check the AI's choice ----------

def check_tool_calls(tool_calls: list[dict], case: dict) -> str:
    """Return PASS, or FAIL with the reason."""

    chosen_tools: list[str] = [call["tool"] for call in tool_calls]

    for tool in case["forbidden"]:
        if tool in chosen_tools:
            return f"FAIL: used forbidden tool {tool}"

    for tool in case["required"]:
        if tool not in chosen_tools:
            return f"FAIL: did not use {tool}"

    for call in tool_calls:
        if call["tool"] not in case["required"]:
            return f"FAIL: unknown tool {call['tool']}"

        if call["arguments"] != case["required"][call["tool"]]:
            return f"FAIL: wrong inputs for {call['tool']}: {call['arguments']}"

    return "PASS"


# ---------- Run every case ----------

def main() -> None:
    """Run each case and print the result."""

    for case in CASES:
        print(f"\n{case['id']}: {case['query']}")

        try:
            tool_calls: list[dict] = choose_tools_with_llm(case["query"])
            result: str = check_tool_calls(tool_calls, case)
            print(result)

            # Step 3: only run the tools if the AI chose correctly.
            if result == "PASS":
                for call in tool_calls:
                    tool_function = TOOLS[call["tool"]]
                    print(f"  {call['tool']}: {tool_function(**call['arguments'])}")

        except Exception as exc:
            # One broken case should not stop the others.
            print(f"ERROR: {exc}")


if __name__ == "__main__":
    main()
