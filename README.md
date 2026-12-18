# AI Evals playground

A small, readable sandbox for learning how to evaluate LLM outputs, using Claude
as both the **model under test** and the **judge**.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ant auth login        # or: export ANTHROPIC_API_KEY=...
```

## Run

```bash
python -m evals.run datasets/capitals.jsonl          # exact-match / contains
python -m evals.run datasets/math.jsonl              # numeric / regex
python -m evals.run datasets/writing.jsonl           # LLM-as-judge with a rubric
python -m evals.run datasets/*.jsonl --model claude-sonnet-5-5 --effort low
pytest                                               # offline grader tests (no API calls)
```

Each run prints a pass/fail table and writes per-case details to `results/`.

## Layout

| Path | What it is |
|---|---|
| `evals/model.py` | One function, `complete()`, that calls Claude (adaptive thinking, explicit effort, refusal fallbacks) |
| `evals/graders.py` | `exact_match`, `contains`, `regex`, `numeric`, `llm_judge` |
| `evals/run.py` | Loads a JSONL dataset, runs cases in parallel, grades, summarizes |
| `datasets/*.jsonl` | One test case per line |

## Dataset format

```json
{"id": "capital-france", "grader": "exact_match", "prompt": "...", "expected": "Paris"}
{"id": "apples", "grader": "numeric", "prompt": "...", "expected": 29, "tolerance": 0.01}
{"id": "date", "grader": "regex", "prompt": "...", "pattern": "^2026-12-18$"}
{"id": "email", "grader": "llm_judge", "prompt": "...", "rubric": "1. ...\n2. ...", "pass_score": 4}
```

Optional on any case: `"system"` (a system prompt for the model under test).

## Things to try

1. Compare models or effort levels on the same dataset and diff the `results/` files.
2. Write a case that the deterministic graders get wrong (e.g. "Brasilia" vs "Brasília") and fix the grader.
3. Check the judge: hand-label a few `writing.jsonl` outputs and see how often `llm_judge` agrees with you.
4. Add a dataset for a real task you care about.

Every run calls the API and costs money; start with one small dataset.
