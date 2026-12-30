"""
Lesson 34: Repeated Trials

Repeated trials = Ask the same question several times,
because an AI can give a different answer each time.

What is evaluated: how reliably the AI picks the correct label.

Test cases:
    REP001 - login problem, expects account_access
    REP002 - wrong balance, expects credit_report
    REP003 - score drop, expects credit_score

How each trial is marked:
    PASS  - the label matches the expected label
    FAIL  - any other reply
    ERROR - the AI call did not complete

Per-trial pass rate = Correct attempts / All attempts.
Observed pass@k = Share of cases with at least one successful attempt.
Observed pass^k = Share of cases where every attempt succeeds.

Run:
    python Intermediate/Lesson_34_RepeatedTrials.py

Live AI calls: 15 (3 cases x 5 trials)

Needs Lesson 27 in the same folder.
"""

from collections import Counter
from time import perf_counter

from Lesson_27_RetrievalEval import ask_model

TRIALS: int = 5

CASES: list[dict[str, str]] = [
    {
        "id": "REP001",
        "query": "I cannot log in.",
        "expected": "account_access",
    },
    {
        "id": "REP002",
        "query": "My lender recorded the wrong balance.",
        "expected": "credit_report",
    },
    {
        "id": "REP003",
        "query": "Why did my score fall after a credit application?",
        "expected": "credit_score",
    },
]


def classify_with_llm(query: str) -> str:
    """Execute one live classification trial."""

    prompt: str = f"""
Classify the main customer concern.

Allowed labels:
account_access
credit_report
credit_score

Return exactly one label.

Question:
{query}
"""

    return ask_model(prompt).strip().lower()


def run_trials_with_llm(case: dict[str, str]) -> dict:
    """Run every trial for one case and summarise the results."""

    statuses: list[str] = []
    predictions: list[str] = []
    latencies: list[float] = []

    for trial in range(1, TRIALS + 1):

        start: float = perf_counter()
        error: str = "-"

        try:
            actual: str = classify_with_llm(case["query"])
            predictions.append(actual)
            status: str = "PASS" if actual == case["expected"] else "FAIL"

        except Exception as exc:
            # One failed call should not stop the other trials.
            status = "ERROR"
            error = str(exc)

        latencies.append(perf_counter() - start)
        statuses.append(status)

        print(case["id"], "Trial", trial, status, error)

    passed: int = statuses.count("PASS")
    errors: int = statuses.count("ERROR")

    return {
        "id": case["id"],
        "passed": passed,
        "errors": errors,
        # Errors count as attempts, because a user would see them as failures.
        "pass_rate": passed / TRIALS,
        "any_success": passed > 0,
        "all_success": passed == TRIALS,
        # Consistent means the same label every time, even if it is wrong.
        "consistent": errors == 0 and len(set(predictions)) == 1,
        "predictions": dict(Counter(predictions)),
        "mean_latency": sum(latencies) / TRIALS,
    }


def main() -> None:
    """Run the trials for every case, then print the results."""

    if TRIALS <= 0:
        raise ValueError("TRIALS must be positive")

    summaries: list[dict] = [run_trials_with_llm(case) for case in CASES]

    print("\nFINAL REPEATED TRIAL SUMMARY")

    for summary in summaries:
        print(summary)

    # True counts as 1 and False as 0, so sum() counts the successful cases.
    pass_at_k: float = (
        sum(summary["any_success"] for summary in summaries) / len(summaries)
    )
    pass_power_k: float = (
        sum(summary["all_success"] for summary in summaries) / len(summaries)
    )

    print(f"\nObserved pass@{TRIALS}: {pass_at_k:.2%}")
    print(f"Observed pass^{TRIALS}: {pass_power_k:.2%}")


if __name__ == "__main__":
    main()
