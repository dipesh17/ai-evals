"""
Lesson 31: Multi-turn Evaluation

Question: does the AI remember what the customer said earlier?

Earlier lessons tested one question and one answer. Real customers rarely
give every detail in one message. They add a bit at a time, and expect the
AI to put it together. Forgetting an earlier detail gives a wrong answer,
even if the AI is good at single questions.

An LLM has no memory between calls. Our code keeps the conversation in a
list called history and sends all of it every time.

Scenario: a customer asks about a loan over three messages.

    Turn 1  "I want to borrow £5000."
            Gives the amount. The AI should ask for the term and rate.

    Turn 2  "I want to repay it over three years."
            Gives the term. The AI should ask for the rate.

    Turn 3  "The annual interest rate is 8%. Calculate my repayment."
            Gives the rate. The AI now has everything and must reply with
            JSON, using the amount and term from the earlier turns.

    Typical mistakes: forgetting the £5000 from turn 1, or sending 3
    instead of 36 months.

The same conversation runs twice:

    MT001  Positive test: we send the whole conversation every time.
           The AI can see the earlier messages, so it should PASS.

    MT002  Negative test: we send only the latest message.
           The AI never sees the £5000 or the three years, so it should
           FAIL. If it passed, our test would not be measuring memory.

The AI does not calculate the repayment, because an LLM can get the maths
slightly wrong. It collects the three values and our code calculates.

How it is marked (only the last reply, all three must be true to PASS):
    amount           = 5000, remembered from turn 1
    months           = 36, remembered from turn 2 and converted from years
    annual_rate      = 8, from turn 3

    FAIL lists the values that were wrong, or says the reply was not JSON
    (the AI asked a question instead of answering). ERROR means an AI call
    failed.

Run:
    python Intermediate/Lesson_31_MultiTurnEval.py

Live AI calls: 6 (3 turns for each of the 2 cases).
"""

import json

from Lesson_29_ToolCallEval import ask_model, calculate_loan

TURNS: list[str] = [
    "I want to borrow £5000.",
    "I want to repay it over three years.",
    "The annual interest rate is 8%. Calculate my repayment.",
]

# What the AI should have understood by the end of the conversation.
EXPECTED: dict = {"amount": 5000, "months": 36, "annual_rate": 8}

CASES: list[dict] = [
    {"id": "MT001", "send_whole_conversation": True, "expected_result": "PASS"},
    {"id": "MT002", "send_whole_conversation": False, "expected_result": "FAIL"},
]


# ---------- Have the conversation ----------

def reply_with_llm(messages: list[dict]) -> str:
    """Send the messages to the AI and return its next reply."""

    prompt: str = f"""
You are a loan calculation assistant.

Use all previous conversation messages.
Do not invent missing information.

If information is missing, ask for it.
When amount, term and rate are available, reply with only JSON,
with no Markdown code fences, containing these numbers:
amount, months, annual_rate.
Do not calculate the repayment.

annual_rate is a percentage, so 8% is 8.

Conversation:
{json.dumps(messages)}
"""

    return ask_model(prompt)


def run_conversation_with_llm(send_whole_conversation: bool) -> str:
    """Send each customer message in turn. Return the AI's last reply."""

    history: list[dict] = []
    ai_reply: str = ""

    for message in TURNS:
        history.append({"role": "user", "content": message})

        if send_whole_conversation:
            ai_reply = reply_with_llm(history)
        else:
            # We are failing forcefully - Only the latest message, so the AI forgets the earlier ones.
            ai_reply = reply_with_llm(history[-1:])

        # Keep the AI's reply too, so the next turn sees both sides.
        history.append({"role": "assistant", "content": ai_reply})

        print(f"Customer: {message}")
        print(f"AI: {ai_reply}\n")

    return ai_reply


# ---------- Check the last reply ----------

def evaluate_last_reply(ai_reply: str) -> str:
    """Return PASS, or FAIL with the values that were wrong."""

    try:
        answer: dict = json.loads(ai_reply)
    except json.JSONDecodeError:
        return "FAIL: reply is not JSON"

    wrong: list[str] = [
        name for name in EXPECTED if answer.get(name) != EXPECTED[name]
    ]

    if wrong:
        return "FAIL: " + ", ".join(wrong)

    return "PASS"


def main() -> None:
    """Run the conversation for each case and print the result."""

    for case in CASES:
        print(f"\n===== {case['id']} (should {case['expected_result']}) =====\n")

        try:
            ai_reply: str = run_conversation_with_llm(case["send_whole_conversation"])

            print(f"Expected response: {json.dumps(EXPECTED)}")
            print(f"AI response:       {ai_reply}")

            result: str = evaluate_last_reply(ai_reply)
            print(f"Expected result:   {case['expected_result']}")
            print(f"Actual result:     {result}")

            # The AI got the values right, so our code can do the maths.
            if result == "PASS":
                print(f"Monthly repayment: £{calculate_loan(**EXPECTED):.2f}")

        except Exception as exc:
            # One broken case should not stop the other.
            print(f"ERROR: {exc}")


if __name__ == "__main__":
    main()
