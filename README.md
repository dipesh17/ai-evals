# AI Evals

Hands-on Python lessons on evaluating AI answers. You start with an exact-match
check and work up to LLM judges, human review and retrieval metrics. Every
lesson uses fictional UK credit-report support data.

## Is this for you?

**Yes, if you:**

- Test or build LLM features and want evidence, not "the model looks good".
- Are a tester or QA engineer moving into AI quality work.
- Are an AI or software engineer who wants to learn how to engineer evals: building
  datasets, graders and judges into how you test LLM features.
- Can read and run short Python scripts. No machine-learning background is needed.

**Probably not, if you:**

- Want a ready-made evaluation framework or a production library.
- Need an evaluation platform such as Langfuse, Braintrust or Inspect. The
  lessons use plain Python, not those tools.

## What you will learn

- Turn a requirement into a labelled test set, and check the dataset before you run it.
- Write graders (exact match, regex, schema, business rules, metrics) and test them first.
- Run an eval against a live model and save the results.
- Compare runs and break results down by difficulty or category.
- Judge answers with humans, with an LLM judge, and check the judge against human labels.
- Measure retrieval quality with precision, recall, MRR and NDCG.

## Requirements

| Requirement | Needed for |
| --- | --- |
| Python 3.10 or newer | All lessons |
| [Claude Code](https://docs.anthropic.com/en/docs/claude-code) CLI (`claude`), signed in | Live Claude calls: lessons 03, 04, 10, 18–25, 27 |
| [Codex CLI](https://github.com/openai/codex) (`codex`), signed in | Live OpenAI calls: the same lessons |
| A Claude subscription and a ChatGPT subscription | The CLIs use these instead of pay-per-token API credits |

Most lessons run offline, with canned answers. Only the lessons above call a model.

## Quick start

```bash
git clone https://github.com/dipesh17/ai-evals.git
cd ai-evals

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # then set the models you want
.venv/bin/python Beginner/Lesson_01_FirstExactMatchEval.py
```

### Configure `.env`

```dotenv
ANTHROPIC_MODEL=claude-haiku-4-5
OPEN_AI_MODEL=gpt-6-luna
USE_TOOLS=false
```

- `ANTHROPIC_MODEL` is the default Claude model.
- `OPEN_AI_MODEL` is the default Codex model.
- `USE_TOOLS=false` means models answer from their own knowledge. Set it to
  `true` to let them search the web.

**Keep `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` unset** in your shell. If they
are set, the CLIs bill your API account instead of your subscription.

Then check that both providers answer:

```bash
.venv/bin/python check_config.py
```

## The lessons

The lessons live in [`Beginner/`](Beginner) (01–16) and
[`Intermediate/`](Intermediate) (17–27). [`AI_EVALS_WORKBOOK.md`](AI_EVALS_WORKBOOK.md)
lists every lesson with a one-line summary and explains how to work through them.

Run lessons from the repository root:

```bash
.venv/bin/python Beginner/Lesson_02_EvalRunnerWithFakeAnswers.py
.venv/bin/python Beginner/Lesson_04_FullEvalRunAndSaveResults.py claude
.venv/bin/python Beginner/Lesson_04_FullEvalRunAndSaveResults.py codex --model <model-name>
```

| Part | Lessons | What it covers |
| --- | --- | --- |
| Build a small eval | 01–09 | Test cases, graders, a runner, live calls, saving results, dataset validation |
| Grade with code | 10–16 | Live breakdowns, numerical, regex, schema and business-rule checks, metrics, composite checks |
| Human and LLM judges | 17–26 | Error analysis, human evaluation, golden datasets, LLM judges, rubrics, pairwise comparison, judge validation |
| Retrieval | 27 | Measuring whether retrieval finds the right documents |

### Shared code

- **`llm_adapter.py`** provides `ask_model()`, which sends a prompt to Claude or
  Codex and returns the reply as text:

  ```python
  from llm_adapter import ask_model

  ask_model("Hello", provider="claude")
  ask_model("Hello", provider="codex", model="gpt-6-luna")
  ask_model("Latest news?", provider="claude", web_search=True)
  ```

  Each call prints which provider and model answered.

- **`check_config.py`** checks that both CLIs are installed, signed in and answering.

### Datasets and results

- `datasets/` holds the fictional cases in JSON and JSONL, plus a knowledge base
  for the retrieval lesson.
- `results/` is created by the live lessons. Each saved run records its provider
  and model. The folder is git-ignored.

## Repository layout

```
.
├── AI_EVALS_WORKBOOK.md      Lesson list and how to work through them
├── Beginner/                 Lessons 01–16
├── Intermediate/             Lessons 17–27
├── datasets/                 Fictional test cases and knowledge base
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
  that `claude` and `codex` each answer on their own first.
- **Calls are billed to an API account.** Unset `ANTHROPIC_API_KEY` and
  `OPENAI_API_KEY` in your shell, then restart the terminal.
- **`ModuleNotFoundError`.** Make sure the virtual environment is active and
  you run the lesson from the repository root.
- **Scores change between runs.** Live models are not deterministic. Compare
  runs over several cases rather than trusting a single number.

## Contributing

This is a personal learning repository. Issues and suggestions are welcome. If
you find a broken command or an unclear step, open an issue with the lesson
file name and the output you saw.

## Licence

No licence has been added yet.
