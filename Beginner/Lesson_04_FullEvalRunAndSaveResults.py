"""
Lesson 04 - Run the full eval against a real LLM and save the results

Scenario
--------
Same credit bureau support chatbot as Lessons 02 and 03. We now run
every test case in CASES through a real model (Claude or Codex) and
grade each answer.

Why
---
One case proves little. A full run gives a score for the whole
dataset, and saved results let us compare runs after a prompt or
model change and see which cases failed. ERROR is kept apart from
FAIL because a failed API call says nothing about the model's answer.

What we are trying to achieve
-----------------------------
- Build a prompt for each case with build_prompt() and send it with
  ask_model() from llm_adapter.py.
- Grade each answer with exact_match() and mark it PASS, FAIL, or
  ERROR. An ERROR means the model call failed, not that the answer
  was wrong.
- Save every case to results/<provider>_<run_id>.jsonl so each run
  can be checked later.
- Also save the FAIL cases to results/failed_<provider>_<run_id>.jsonl
  and the ERROR cases to results/error_<provider>_<run_id>.jsonl, with
  only the expected and actual answers (or the error) for each one.
  A file is only created when that kind of case exists.
- Print the pass count and two accuracy numbers: one that ignores
  errors, and one that counts them as misses.

Run it from this folder:
    python Lesson_04_FullEvalRunAndSaveResults.py claude
    python Lesson_04_FullEvalRunAndSaveResults.py codex --model <model-name>
"""

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from Lesson_02_EvalRunnerWithFakeAnswers import CASES, exact_match
from Lesson_03_AskRealLLMAndGrade import build_prompt
from llm_adapter import ask_model, resolve_model

# The fields shown in the failed and error files, so each one reads on its own.
SUMMARY_FIELDS = ["id", "query", "expected", "actual", "status", "error", "provider", "model", "run_id"]


def write_summary(results_dir, label, provider, run_id, records):
    if not records:
        return None

    path = results_dir / f"{label}_{provider}_{run_id}.jsonl"
    with path.open("x", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def run_eval(provider, model=None):
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")

    # Log the model that actually answers, including the .env default when none was passed.
    resolved_model = resolve_model(provider, model)

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    path = results_dir / f"{provider}_{run_id}.jsonl"

    counts = {"PASS": 0, "FAIL": 0, "ERROR": 0}
    failures = []
    errors_found = []

    with path.open("x", encoding="utf-8") as file:
        for case in CASES:
            prompt = build_prompt(case["query"])
            actual = None
            error = None
            start = perf_counter()

            try:
                actual = ask_model(prompt, provider, model)
                status = "PASS" if exact_match(actual, case["expected"]) else "FAIL"
            except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
                status = "ERROR"
                error = str(exc)

            elapsed = perf_counter() - start
            counts[status] += 1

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
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()

            if status == "FAIL":
                failures.append({key: record[key] for key in SUMMARY_FIELDS})
            elif status == "ERROR":
                errors_found.append({key: record[key] for key in SUMMARY_FIELDS})

            print(f'{case["id"]}: {status}')

    failed_path = write_summary(results_dir, "failed", provider, run_id, failures)
    error_path = write_summary(results_dir, "error", provider, run_id, errors_found)

    passed, failed, errors = counts["PASS"], counts["FAIL"], counts["ERROR"]
    completed = passed + failed

    print(f"Passed: {passed} | Failed: {failed} | Errors: {errors}")

    # Errors are excluded here, so this shows how good the model is when it answers.
    if completed:
        print(f"Accuracy on completed cases: {passed / completed:.1%}")
    else:
        print("Accuracy: unavailable")

    # Errors count as misses here, so this shows the overall result of the run.
    print(f"End-to-end pass rate: {passed / len(CASES):.1%}")

    print(f"Results: {path}")

    if failed_path:
        print(f"Failed cases: {failed_path}")
    if error_path:
        print(f"Error cases: {error_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("provider", choices=["claude", "codex"])
    parser.add_argument("--model", default=None)

    args = parser.parse_args()
    run_eval(args.provider, args.model)
