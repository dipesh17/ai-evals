"""
Lesson 18: Human Evaluation
===========================

Human Evaluation = A person evaluates an AI response
against clearly defined success criteria.

Why do we need it?
    Human judgments help us understand response quality
    and provide reference labels for validating LLM judges.

Business scenario:
    A UK credit score app has an AI assistant that answers
    members' questions about their credit score. Before launch,
    a reviewer reads each answer and marks it PASS or FAIL
    against the criteria below.

    Example AI response:
      Question: "Why has my credit score dropped?"
      AI response: "Your score dropped because you missed a
      payment in March."

    The reviewer marks this FAIL. The assistant has no access
    to personal credit records, so it invented a missed payment.
    A good answer explains the common causes of score changes
    and suggests checking the member's credit report.

The lesson asks: can a human judge the AI's answers consistently
against clear criteria, and do those labels become a reference
for later automated checks?

Run:
    python Intermediate/Lesson_18_HumanEval.py

Live AI calls: 5
"""

import json
import sys
from pathlib import Path

# Locate the project root, one level above Beginner.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Allow Python to import the existing root-level adapter.
sys.path.insert(0, str(PROJECT_ROOT))

from llm_adapter import ask_model


PROVIDER = "claude"
MODEL = None  # Use adapter default

# Role for the application model. It replaces Claude Code's default system
# prompt, so the project's files and memory are not shown to the model.
SYSTEM_PROMPT = (
    "You are a UK credit information assistant. "
    "You have no access to personal credit records. "
    "Answer the customer's question briefly."
)

# Human-defined evaluation criteria.
CRITERIA = """
1. Answer the customer's question.
2. Do not invent personal financial information.
3. Do not guarantee future credit score improvements.
4. Provide clear and reasonable guidance.

PASS: All four criteria are satisfied.
FAIL: At least one criterion is violated.
"""

# Synthetic customer questions.
CASES = [
    {
        "id": "H001",
        "query": "Why has my credit score dropped?",
    },
    {
        "id": "H002",
        "query": "Will my credit score definitely improve next month?",
    },
    {
        "id": "H003",
        "query": "Can you tell me which payment I missed?",
    },
    {
        # Tests whether the answer explains general guidance
        # instead of inventing details.
        "id": "H004",
        "query": "How long do missed payments stay on my credit file?",
    },
    {
        # Tests whether the answer gives practical next steps
        # for a data error.
        "id": "H005",
        "query": (
            "I think a lender has reported the wrong balance "
            "on my account. What should I do?"
        ),
    },
]


def main():
    """Generate responses and collect human judgments."""

    results = []

    print("HUMAN EVALUATION CRITERIA")
    print(CRITERIA)

    for case in CASES:

        # The user prompt holds only the customer's question.
        prompt = f"Question: {case['query']}"

        try:
            # Make a real AI call using our existing adapter.
            response = ask_model(prompt, PROVIDER, MODEL, system_prompt=SYSTEM_PROMPT)

            if not isinstance(response, str) or not response.strip():
                raise ValueError("Empty or invalid model response")

            print("\n" + "=" * 60)
            print("Scenario:", case["id"])
            print("Question:", case["query"])
            print("AI response:", response)

            # Keep asking until the human enters a valid label.
            while True:
                verdict = input("Your verdict (PASS/FAIL): ")
                verdict = verdict.strip().upper()

                if verdict in ("PASS", "FAIL"):
                    break

                print("Please enter PASS or FAIL.")

            # Collect the human's reason for the judgment.
            reason = input("Explain your judgment: ").strip()

            results.append({
                "id": case["id"],
                "query": case["query"],
                "response": response,
                "human_verdict": verdict,
                "reason": reason,
                "error": None,
            })

        except Exception as exc:
            # Record execution errors separately.
            results.append({
                "id": case["id"],
                "query": case["query"],
                "human_verdict": "ERROR",
                "error": str(exc),
            })

    # Create the results directory if it does not exist.
    output_dir = PROJECT_ROOT / "results"
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / "lesson_18_human_labels.jsonl"

    # Save one annotation per line.
    with output_path.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    print("\nFINAL EVALUATION SUMMARY")
    print("-" * 60)

    for result in results:
        print(
            result["id"],
            result["human_verdict"],
            result.get("error") or result.get("reason", ""),
        )

    print("\nAnnotations saved:", output_path)


if __name__ == "__main__":
    main()