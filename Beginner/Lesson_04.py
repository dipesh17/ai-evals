import argparse
import json
import subprocess

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter


from Lesson_03 import build_prompt
from llm_adapter import ask_model, resolve_model
from Lesson_02 import CASES, exact_match

def run_eval(provider, model=None):

    run_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    # Log the model that actually answers, including the .env default when none was passed.
    resolved_model = resolve_model(provider, model)

    path = Path("results") / (
        f"{provider}_{run_id}.jsonl"
    )

    path.parent.mkdir(exist_ok=True)

    passed = failed = errors = 0

    with path.open("x", encoding="utf-8") as file:

        for case in CASES:

            prompt = build_prompt(case["query"])

            start = perf_counter()

            actual = None
            error = None

            try:
                actual = ask_model(
                    prompt, provider, model
                )

                success = exact_match(
                    actual, case["expected"]
                )

                status = "PASS" if success else "FAIL"

            except (
                OSError,
                subprocess.SubprocessError,
                RuntimeError,
            ) as exc:

                status = "ERROR"
                error = str(exc)

            elapsed = perf_counter() - start

            passed += int(status == "PASS")
            failed += int(status == "FAIL")
            errors += int(status == "ERROR")

            record = {
                **case,
                "run_id": run_id,
                "provider": provider,
                "model": resolved_model,
                "prompt_version": "v1",
                "prompt": prompt,
                "actual": actual,
                "status": status,
                "error": error,
                "latency_seconds": round(elapsed, 3),
            }

            file.write(
                json.dumps(
                    record, ensure_ascii=False
                ) + "\n"
            )

            file.flush()

            print(f'{case["id"]}: {status}')

    # Completed = cases that got a verdict (PASS or FAIL). ERROR cases are not completed.
    completed = passed + failed

    print(
        f"Passed: {passed} | "
        f"Failed: {failed} | "
        f"Errors: {errors}"
    )

    # Accuracy on completed cases = passed / (passed + failed)
    # Errors are excluded, so this shows how good the model is when it answers.
    # In the f-string, :.1% multiplies by 100, keeps one decimal, and adds a % sign (0.667 -> 66.7%).
    if completed:
        print(
            "Accuracy on completed cases: "
            f"{passed / completed:.1%}"
        )
    else:
        print("Accuracy: unavailable")

    # End-to-end pass rate = passed / total cases in CASES
    # Errors count as misses here, so this shows the overall result of the run.
    print(
        "End-to-end pass rate: "
        f"{passed / len(CASES):.1%}"
    )

    print(f"Results: {path}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "provider",
        choices=["claude", "codex"],
    )

    parser.add_argument(
        "--model",
        default=None,
    )

    args = parser.parse_args()

    run_eval(args.provider, args.model)