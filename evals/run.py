"""Run an eval dataset against Claude and grade every answer.

Usage:
    python -m evals.run datasets/capitals.jsonl
    python -m evals.run datasets/*.jsonl --model claude-sonnet-5-5 --effort low
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

from . import graders, model


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_case(case: dict, args) -> dict:
    row = {"id": case["id"], "grader": case["grader"], "prompt": case["prompt"]}
    try:
        c = model.complete(case["prompt"], system=case.get("system"), model=args.model, effort=args.effort)
        row.update(output=c.text, stop_reason=c.stop_reason, served_by=c.model,
                   input_tokens=c.input_tokens, output_tokens=c.output_tokens)
        if c.stop_reason == "refusal":
            g = graders.Grade(0.0, False, "model refused")
        elif case["grader"] == "llm_judge":
            g = graders.llm_judge(c.text, case, judge_model=args.judge_model)
        else:
            g = graders.GRADERS[case["grader"]](c.text, case)
        row.update(score=g.score, passed=g.passed, reason=g.reason, **g.extra)
    except anthropic.APIError as e:
        row.update(score=0.0, passed=False, error=f"{type(e).__name__}: {e}")
    return row


def run_dataset(path: Path, args) -> dict:
    cases = load_cases(path)
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        rows = list(pool.map(lambda c: run_case(c, args), cases))

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = Path("results") / f"{path.stem}-{args.model}-{stamp}.jsonl"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    n = len(rows)
    passed = sum(r["passed"] for r in rows)
    summary = {
        "dataset": path.name,
        "model": args.model,
        "cases": n,
        "pass_rate": passed / n if n else 0.0,
        "mean_score": sum(r["score"] for r in rows) / n if n else 0.0,
        "errors": sum("error" in r for r in rows),
        "output_tokens": sum(r.get("output_tokens", 0) for r in rows),
        "results_file": str(out),
    }
    print(f"\n== {path.name}  ({args.model}, effort={args.effort})")
    for r in rows:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"  [{mark}] {r['id']:<24} score={r['score']:.2f}  {r.get('error') or r.get('reason', '')[:80]}")
    print(f"  -> pass rate {summary['pass_rate']:.0%}, mean score {summary['mean_score']:.2f}, "
          f"{summary['errors']} errors. Details: {out}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("datasets", nargs="+", type=Path)
    p.add_argument("--model", default=model.DEFAULT_MODEL, help="model under test")
    p.add_argument("--judge-model", default=model.DEFAULT_MODEL, help="model used by llm_judge")
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--concurrency", type=int, default=4)
    args = p.parse_args()
    for path in args.datasets:
        run_dataset(path, args)


if __name__ == "__main__":
    main()
