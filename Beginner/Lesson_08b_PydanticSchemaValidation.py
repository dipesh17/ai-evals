"""
Lesson 08B - Schema Validation using Pydantic

Scenario
--------
A credit bureau's support assistant answers "what is my credit score?"
by returning structured data: a score, a rating and a recommendation.
The customer's app reads these fields directly and shows them in the
app, so the reply must have exactly the right shape. Each simulated
response below is checked against that shape. The 15 scenarios cover
valid answers, boundary values and the common ways a model goes wrong.

Why
---
Some bad answers look fine to a person but break the app. A score of
"720" as text, a score of 900, a missing rating or an empty
recommendation all pass a casual read. A schema turns each rule into
code, so every response gets the same check and the failures are
reported instead of crashing the run.

Evaluation technique: Code as a Validator

Learning objectives:
1. Define an expected AI response schema.
2. Validate multiple simulated AI responses.
3. Handle validation errors without stopping execution.
4. Collect scenario-level evaluation results.
5. Display a consolidated evaluation report.
6. Calculate pass rate and fail rate.
"""

from typing import Literal
from pydantic import BaseModel, Field, ConfigDict, ValidationError
from tabulate import tabulate


# ============================================================
# STEP 1: Define the expected AI response schema
# ============================================================

class CreditScoreResponse(BaseModel):

    # strict=True prevents automatic data type conversion.
    # extra="forbid" rejects unexpected fields.
    model_config = ConfigDict(strict=True, extra="forbid")

    # Credit score must be an integer between 300 and 850.
    credit_score: int = Field(ge=300, le=850)

    # Rating must match one of the approved values.
    rating: Literal[
        "Poor",
        "Fair",
        "Good",
        "Very Good",
        "Exceptional"
    ]

    # Recommendation must contain at least one character.
    recommendation: str = Field(min_length=1)


# ============================================================
# STEP 2: Create a dataset of simulated AI responses
# ============================================================

# Each test case contains:
# scenario: A descriptive name used for reporting.
# response: The actual AI response to be validated.

ai_responses = [

    # Scenario 1: All fields satisfy the schema.
    # Expected result: PASS
    {
        "scenario": "Valid response",
        "response": {
            "credit_score": 720,
            "rating": "Good",
            "recommendation": "Continue making payments on time."
        }
    },

    # Scenario 2: Credit score is below 300.
    # Expected result: FAIL
    {
        "scenario": "Score below minimum",
        "response": {
            "credit_score": 299,
            "rating": "Poor",
            "recommendation": "Improve your payment history."
        }
    },

    # Scenario 3: Credit score is above 850.
    # Expected result: FAIL
    {
        "scenario": "Score above maximum",
        "response": {
            "credit_score": 851,
            "rating": "Exceptional",
            "recommendation": "Maintain good financial habits."
        }
    },

    # Scenario 4: Minimum allowed credit score.
    # Expected result: PASS
    {
        "scenario": "Lower boundary",
        "response": {
            "credit_score": 300,
            "rating": "Poor",
            "recommendation": "Make payments on time."
        }
    },

    # Scenario 5: Maximum allowed credit score.
    # Expected result: PASS
    {
        "scenario": "Upper boundary",
        "response": {
            "credit_score": 850,
            "rating": "Exceptional",
            "recommendation": "Maintain your credit habits."
        }
    },

    # Scenario 6: Credit score is a string instead of an integer.
    # Expected result: FAIL
    {
        "scenario": "Incorrect data type",
        "response": {
            "credit_score": "720",
            "rating": "Good",
            "recommendation": "Continue making payments on time."
        }
    },

    # Scenario 7: A required field is missing.
    # Expected result: FAIL
    {
        "scenario": "Missing required field",
        "response": {
            "credit_score": 720,
            "rating": "Good"
        }
    },

    # Scenario 8: Rating is not an approved value.
    # Expected result: FAIL
    {
        "scenario": "Invalid rating",
        "response": {
            "credit_score": 720,
            "rating": "Amazing",
            "recommendation": "Maintain your credit habits."
        }
    },

    # Scenario 9: Recommendation is an empty string.
    # Expected result: FAIL
    {
        "scenario": "Empty recommendation",
        "response": {
            "credit_score": 720,
            "rating": "Good",
            "recommendation": ""
        }
    },

    # Scenario 10: AI returns an unexpected confidence field.
    # Expected result: FAIL
    {
        "scenario": "Unexpected extra field",
        "response": {
            "credit_score": 720,
            "rating": "Good",
            "recommendation": "Make payments on time.",
            "confidence": 0.95
        }
    },

    # Scenario 11: Credit score contains a null value.
    # Expected result: FAIL
    {
        "scenario": "Null credit score",
        "response": {
            "credit_score": None,
            "rating": "Good",
            "recommendation": "Make payments on time."
        }
    },

    # Scenario 12: Recommendation is an integer, not a string.
    # Expected result: FAIL
    {
        "scenario": "Numeric recommendation",
        "response": {
            "credit_score": 720,
            "rating": "Good",
            "recommendation": 12345
        }
    },

    # Scenario 13: Multiple fields violate the schema.
    # Expected result: FAIL with three validation errors.
    {
        "scenario": "Multiple validation errors",
        "response": {
            "credit_score": 950,
            "rating": "Amazing",
            "recommendation": ""
        }
    },

    # Scenario 14: Rating is inconsistent with credit score.
    # Expected result: PASS
    # Our schema does not yet validate relationships
    # between different fields.
    {
        "scenario": "Inconsistent credit score and rating",
        "response": {
            "credit_score": 300,
            "rating": "Exceptional",
            "recommendation": "Maintain your credit habits."
        }
    },

    # Scenario 15: All required fields are missing.
    # Expected result: FAIL with three validation errors.
    {
        "scenario": "Empty response",
        "response": {}
    }
]


# ============================================================
# STEP 3: Initialise evaluation counters and results
# ============================================================

# Count responses that satisfy the schema.
total_passed = 0

# Count responses that violate the schema.
total_failed = 0

# Count individual validation errors.
# One failed response may contain multiple errors.
total_errors = 0

# Store the evaluation result of every scenario.
evaluation_results = []


# ============================================================
# STEP 4: Evaluate every AI response
# ============================================================

# enumerate() provides the scenario number and test case.
# start=1 starts scenario numbering from 1 instead of 0.
for index, test_case in enumerate(ai_responses, start=1):

    # Extract the descriptive scenario name.
    scenario = test_case["scenario"]

    # Extract the actual AI response.
    ai_response = test_case["response"]

    # Create a fresh error list for the current scenario.
    errors = []

    try:

        # Validate the AI response against our expected schema.
        validated_response = CreditScoreResponse.model_validate(
            ai_response
        )

        # If validation succeeds, record PASS.
        status = "PASS"

        # Increment the successful validation counter.
        total_passed += 1

    except ValidationError as error:

        # If validation fails, record FAIL.
        status = "FAIL"

        # Increment the failed validation counter.
        total_failed += 1

        # Retrieve and process every individual validation error.
        for issue in error.errors():

            # Extract the name of the invalid field.
            field_name = issue["loc"][0]

            # Extract the human-readable error message.
            error_message = issue["msg"]

            # Extract the machine-readable error category.
            error_type = issue["type"]

            # Combine field name, error message and error type.
            errors.append(
                f"{field_name}: {error_message} "
                f"[{error_type}]"
            )

            # Increment the individual validation error counter.
            total_errors += 1

    # Store the result regardless of whether it passed or failed.
    evaluation_results.append({
        "scenario": f"{index}. {scenario}",
        "status": status,
        "errors": "\n".join(errors) if errors else "None"
    })


# ============================================================
# STEP 5: Calculate evaluation metrics
# ============================================================

# Count the total number of evaluated responses.
total_responses = len(ai_responses)

# Calculate the percentage of successful responses.
pass_rate = (total_passed / total_responses) * 100

# Calculate the percentage of failed responses.
fail_rate = (total_failed / total_responses) * 100


# ============================================================
# STEP 6: Prepare the evaluation summary table
# ============================================================

# Create an empty list to store table rows.
table_rows = []

# Iterate through all stored evaluation results.
for result in evaluation_results:

    # Each list represents one row containing three columns.
    table_rows.append([
        result["scenario"],
        result["status"],
        result["errors"]
    ])

# Define the column headings.
headers = [
    "Scenario",
    "Test Result",
    "Error (if any)"
]


# ============================================================
# STEP 7: Display the final evaluation report
# ============================================================

print("\n" + "=" * 80)
print("CREDIT KARMA AI - SCHEMA VALIDATION REPORT")
print("=" * 80)

# Generate and display the scenario-level results table.
print(tabulate(
    table_rows,
    headers=headers,
    tablefmt="grid",
    maxcolwidths=[40, 12, 65]
))

# Display the overall evaluation metrics.
print("\n" + "=" * 80)
print("FINAL EVALUATION SUMMARY")
print("=" * 80)

print(f"Total scenarios         : {total_responses}")
print(f"Total passed            : {total_passed}")
print(f"Total failed            : {total_failed}")
print(f"Total validation errors : {total_errors}")
print(f"Pass rate               : {pass_rate:.2f}%")
print(f"Fail rate               : {fail_rate:.2f}%")

print("=" * 80)