# AI Evals Workbook

This workbook guides you through 27 short Python lessons. Each lesson shows one
way to check whether an AI answer is good enough, using fictional UK
credit-report support data.

## Before you start

- Python 3.10 or newer.
- Install the dependencies in a virtual environment:

  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -r requirements.txt
  ```

- Most lessons run offline. Lessons 03, 04, 10, 18–25 and 27 call a model through
  the Claude Code (`claude`) and Codex (`codex`) CLIs. Sign in to both, keep
  `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` unset, then run
  `.venv/bin/python check_config.py`. See the [README](README.md) for details.

## How to work a lesson

1. Read the scenario at the top of the file and predict the result.
2. Run the file from the repository root:

   ```bash
   .venv/bin/python Beginner/Lesson_01_FirstExactMatchEval.py
   ```

3. Change one input or expected label, run it again, and explain what changed.

Live scores can vary between runs. That is part of what the lessons teach.

## Part 1: Build a small eval (lessons 01–09)

| Lesson | File | What it teaches |
| --- | --- | --- |
| 01 | `Beginner/Lesson_01_FirstExactMatchEval.py` | One answer, one exact-match check |
| 02 | `Beginner/Lesson_02_EvalRunnerWithFakeAnswers.py` | Run a whole dataset through a grader, using canned answers |
| 03 | `Beginner/Lesson_03_AskRealLLMAndGrade.py` | Your first live model call, graded by the same code |
| 04 | `Beginner/Lesson_04_FullEvalRunAndSaveResults.py` | A full live run, saved to `results/`. Pass the provider: `claude` or `codex` |
| 05 | `Beginner/Lesson_05_LoadDatasetFromJSON.py` | Load test cases from a JSON file |
| 06 | `Beginner/Lesson_06_StoreDatasetAsJSONL.py` | Store one test case per line (JSONL) |
| 07 | `Beginner/Lesson_07_TypedEvalCaseDataclass.py` | Give each test case a type with a dataclass |
| 08 | `Beginner/Lesson_08_ValidateDatasetRecords.py` | Check every record before running an eval |
| 08b | `Beginner/Lesson_08b_PydanticSchemaValidation.py` | The same validation with Pydantic |
| 09 | `Beginner/Lesson_09_ProfileDatasetCoverage.py` | See what the dataset covers and what it misses |

## Part 2: Grade with code (lessons 10–16)

| Lesson | File | What it teaches |
| --- | --- | --- |
| 10 | `Beginner/Lesson_10_LiveEvalWithDifficultyBreakdown.py` | A live run, with results broken down by difficulty. Pass the provider |
| 11 | `Beginner/Lesson_11_NumericalEval.py` | Is a number close enough? |
| 12 | `Beginner/Lesson_12_RegexEval.py` | Keyword and regex checks |
| 13 | `Beginner/Lesson_13_SchemaEval.py` | Check structured (JSON) output against a schema |
| 14 | `Beginner/Lesson_14_BusinessRuleEval.py` | Check business rules in an answer |
| 15 | `Beginner/Lesson_15_*Cal.py` (10 files) | Retrieval and classification metrics: precision, recall, F1, precision@k, recall@k, reciprocal rank, MRR, DCG, IDCG and NDCG |
| 16 | `Beginner/Lesson_16_CompositeEval.py` | Combine several checks into one verdict |

## Part 3: Human review and LLM judges (lessons 17–26)

| Lesson | File | What it teaches |
| --- | --- | --- |
| 17 | `Intermediate/Lesson_17_ErrorAnalysis.py` | Read AI answers by hand and mark each one PASS or FAIL |
| 18 | `Intermediate/Lesson_18_HumanEval.py` | Judge answers against written criteria, and save the labels |
| 19 | `Intermediate/Lesson_19_GoldenDataset.py` | A reviewed "golden" dataset, split into development and held-out cases |
| 20 | `Intermediate/Lesson_20_Binary_LLM_As_Judge.py` | A model judges one criterion as PASS or FAIL |
| 21 | `Intermediate/Lesson_21_ReferenceBasedEval.py` | Check an answer against trusted reference text |
| 22 | `Intermediate/Lesson_22_ReferenceFreeEval.py` | Judge answer quality without a reference answer |
| 23 | `Intermediate/Lesson_23_RubricEval.py` | Score against a rubric that defines every score |
| 24 | `Intermediate/Lesson_24_MultiCriteriaEval.py` | Combine code checks with LLM judges |
| 25 | `Intermediate/Lesson_25_PairwiseEval.py` | Pick the better of two answers, and watch for position bias |
| 26 | `Intermediate/Lesson_26_JudgeValidation.py` | Measure how often a judge agrees with human labels |

## Part 4: Retrieval (lesson 27)

| Lesson | File | What it teaches |
| --- | --- | --- |
| 27 | `Intermediate/Lesson_27_RetrievalEval.py` | Measure whether retrieval finds the right supporting documents |

## Data and results

- `datasets/` holds the fictional test cases. `credit_report_v1` and
  `credit_report_v2` map customer queries to an intent. `credit_support_golden_v1`
  holds the reviewed golden cases for Lesson 19. `credit_knowledge_base_v1` holds
  the documents for Lesson 27.
- `results/` is created by the live lessons. It is git-ignored.
