# AI Evals

A hands-on course in evaluating LLM outputs. You start with a tiny pass/fail
check in plain Python and end with a release gate, a judge that grades other
models, and experiments you can compare with statistics.

The running example is a fictional UK credit-report support assistant (and,
in the final lab, a QE test-case generator). Every lesson uses made-up data, so
nothing here touches real customers.

## What you will get out of it

By working through the course you will be able to:

- Turn a plain-English requirement into a labelled test set, with slices for
  routine, edge, and critical cases.
- Write deterministic graders (exact match, regex, schema, business rules) and
  test the grader itself before trusting it.
- Run an eval against a live model, save every run, and compare two runs
  case by case to see what changed.
- Break results down by slice so an overall score does not hide a failing group.
- Use an LLM as a judge, check it against human labels, and measure how often it
  agrees with you.
- Score retrieval (precision, recall, MRR, NDCG) and agent behaviour.
- Put the results behind a release gate that can fail a CI build.
- Recognise the same eval ported to Langfuse, Braintrust and Inspect.

## Who this is for

- Testers and QA engineers moving into AI quality work.
- Developers who build LLM features and want a repeatable way to measure them.
- Anyone who has been told "the model looks good" and wants evidence instead.

You do not need prior machine-learning knowledge. You do need to be comfortable
reading and running short Python scripts.

## Prerequisites

| Requirement | Why | Needed for |
| --- | --- | --- |
| Python 3.10 or newer | Language used by every lesson | All lessons |
| Git | To clone the repository | Setup |
| [Claude Code](https://docs.anthropic.com/en/docs/claude-code) CLI (`claude`), signed in | Live Claude calls run through this CLI | Lessons 3, 4, 10 and the live part of the workbook |
| [Codex CLI](https://github.com/openai/codex) (`codex`), signed in | Live OpenAI calls run through this CLI | Same as above, for the second provider |
| A Claude subscription and a ChatGPT subscription | The CLIs use these instead of pay-per-token API credits | Live calls |
| Python 3.12 (optional) | Lessons 10–12 use optional SDKs in a separate environment | Platform labs only |

**Most lessons run offline.** The core harness (Lessons 1–2), the dataset and
metric lessons, and the error-analysis lesson use canned or fixed data, so they
need no subscription or network access. Only the lessons that call a model
(Lessons 3, 4 and 10, plus the live parts of the workbook) need the CLIs.

Install the CLIs on macOS with Homebrew if you like:

```bash
brew install codex
claude   # follow the prompt to sign in
codex login
```

## Installation

```bash
git clone https://github.com/dipesh17/ai-evals.git
cd ai-evals

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # then edit .env as described below
```

### Configure `.env`

Open `.env` and set the models you want to test:

```dotenv
ANTHROPIC_MODEL=claude-haiku-4-5
OPEN_AI_MODEL=gpt-6-luna
USE_TOOLS=false
```

- `ANTHROPIC_MODEL` is the Claude model used by default.
- `OPEN_AI_MODEL` is the Codex model used by default.
- `USE_TOOLS=false` means the models answer from their own knowledge. Set it to
  `true` to let them search the web, which is only useful for the web-search
  examples.

**Keep `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` unset** in your shell. If they
are set, the CLIs bill your API account instead of your subscription.

### Check that the live providers work

```bash
.venv/bin/python check_config.py
```

You should see one answer from Claude and one from OpenAI. If one fails, the
message says what is missing, usually that the CLI is not installed or not
signed in.

## How to use the repository

The course has two layers that work together.

### 1. The workbook (the guided path)

[`AI_EVALS_WORKBOOK.md`](AI_EVALS_WORKBOOK.md) is the course itself. It has 17
sections. Each one gives you:

1. A short scenario and a prediction to make before you run anything.
2. Code to type or paste into a new `eval_course/` folder.
3. The command to run and the output to expect.
4. A one-paragraph explanation of why it works.

Work through it in order. Lessons build on each other, so the later ones assume
the earlier harness exists.

| Part | Sections | What you build |
| --- | --- | --- |
| Local harness | 1–4 | Test cases, a scorer you test first, a replayable runner, and live models with failure paths |
| Experiments and judging | 5–9 | Paired comparisons, slice analysis, human review, an LLM judge, and judge validation |
| Platforms | 10–12 | The same eval in Langfuse, Braintrust and Inspect |
| Advanced evaluation | 13–16 | RAG retrieval, agent evaluation, uncertainty in comparisons, and a CI release gate |
| Capstone | 17 | Evaluate a QE test-case generator end to end |

### 2. The Python lessons (reference code)

The `Beginner/` and `Intermediate/` folders hold complete, runnable versions of
the ideas. Read them alongside the workbook, or run them on their own.

Each file starts with a docstring that explains the scenario, the learning
objectives and how to run it. Run lessons from the folder that holds them,
because they import each other by name:

```bash
cd Beginner
../.venv/bin/python Lesson_01_FirstExactMatchEval.py
```

Useful starting points:

| File | What it shows |
| --- | --- |
| `Lesson_01_FirstExactMatchEval.py` | The smallest possible eval: one answer, one check |
| `Lesson_02_EvalRunnerWithFakeAnswers.py` | A runner that scores a whole dataset, with canned answers so no model is needed |
| `Lesson_03_AskRealLLMAndGrade.py` | The first live call to a model, graded by the same code |
| `Lesson_04_FullEvalRunAndSaveResults.py` | Full run, with every result saved to `results/` |
| `Lesson_05` to `Lesson_09` | Loading datasets from JSON and JSONL, typed cases, validation and coverage profiling |
| `Lesson_10_LiveEvalWithDifficultyBreakdown.py` | A live run broken down by difficulty |
| `Lesson_11` to `Lesson_14` | Numerical, regex, schema and business-rule evals |
| `Lesson_15_*.py` | Metrics for retrieval and classification: precision, recall, F1, MRR, DCG, NDCG |
| `Lesson_16_CompositeEval.py` | Combining several checks into one verdict |
| `Intermediate/Lesson_17_ErrorAnalysis.py` | Reviewing AI answers by hand and marking each one PASS or FAIL against an expected answer |

Run the lessons that call a model with the provider as an argument:

```bash
cd Beginner
../.venv/bin/python Lesson_04_FullEvalRunAndSaveResults.py claude
../.venv/bin/python Lesson_04_FullEvalRunAndSaveResults.py codex --model <model-name>
```

### 3. Shared code

- **`llm_adapter.py`** exposes one function, `ask_model()`, that sends a prompt
  to Claude or Codex and returns the reply as text. Use it in your own scripts:

  ```python
  from llm_adapter import ask_model

  ask_model("Hello", provider="claude")
  ask_model("Hello", provider="codex", model="gpt-6-luna")
  ask_model("Latest news?", provider="claude", web_search=True)
  ```

  Each call prints which provider and model answered, so you always know what
  you are measuring.

- **`check_config.py`** checks that both CLIs are installed, signed in and
  answering.

### Datasets and results

- `datasets/` holds the fictional test cases in JSON and JSONL. `credit_report_v1`
  is the training set and `credit_report_v2` is the test set, so you can see how
  a prompt change performs on cases it was not tuned for.
- `results/` is created when you run the live lessons. Each run is saved as a
  JSONL file with its provider, model, prompt version and per-case verdicts, so
  you can compare runs later. The folder is git-ignored.

## Repository layout

```
.
├── AI_EVALS_WORKBOOK.md      The guided course (start here)
├── Beginner/                 Lessons 01–16 as runnable Python
├── Intermediate/             Lesson 17: error analysis
├── datasets/                 Fictional test cases (JSON / JSONL)
├── llm_adapter.py            Shared helper for calling Claude and Codex
├── check_config.py           Checks that both providers respond
├── requirements.txt          Python dependencies
├── pyproject.toml            Project metadata
└── .env.example              Template for your local .env
```

## Troubleshooting

- **`claude: command not found` or `Codex CLI not installed`.** Install the CLI
  and make sure it is on your `PATH`. Open a new terminal after installing.
- **A live call hangs or times out.** Each call stops after 180 seconds. Check
  that you are signed in with `claude` and `codex` on their own first.
- **Results look like they were billed to an API account.** Unset
  `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` in your shell, then restart the
  terminal.
- **`ModuleNotFoundError` for a lesson.** Run the file from its own folder
  (`cd Beginner`), and make sure the virtual environment is active.
- **Scores change between runs.** Live models are not deterministic. That is part
  of what the course teaches, so compare runs with the methods in sections 5 and
  15 rather than a single number.

## Contributing

This is a personal learning repository. Issues and suggestions are welcome.
If you find a broken command or an unclear step in the workbook, open an issue
with the section number and the output you saw.

## Licence

No licence has been added yet.
