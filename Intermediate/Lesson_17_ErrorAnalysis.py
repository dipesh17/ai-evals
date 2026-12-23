"""
Lesson 17: Error Analysis

Business scenario:
A credit union runs an AI assistant that answers members'
questions about their credit score and credit report. Before
the assistant is rolled out, a team of human reviewers reads
each AI response and marks it PASS or FAIL against the
expected answer from the member's supplied report.

Example AI response:
  Question: "Why did my credit score drop?"
  Expected: "No mortgage exists in the member's report."
  AI response: "You missed a mortgage payment."

A reviewer marks this FAIL. The AI invented a mortgage
payment that does not exist in the report. The reviewer
records:
  - Observation: what went wrong, in plain language.
  - Failure category: a group such as HALLUCINATION.
  - Severity: how much harm the failure could cause.

The lesson asks: where do the AI's failures cluster, and
which failures must be fixed first?

Learning objectives:
1. Open code human-reviewed AI responses.
2. Group failures into a failure taxonomy.
3. Measure failure frequency and failure category percentage.
4. Compare severity levels to prioritise fixes.
5. Calculate pass rate and failure rate.
6. Separate critical failures for immediate review.

Run:
    python Intermediate/Lesson_17_ErrorAnalysis.py

Dependencies:
    Python standard library only (collections.Counter).

This file is self-contained. All responses are handwritten,
and every human annotation is stored alongside its AI response.

All data is synthetic.
"""

from collections import Counter


# ============================================================
# LESSON 17 - ERROR ANALYSIS
# ============================================================

# Error Analysis:
# Understand WHAT went wrong in AI responses.

# Open Coding:
# Manually review AI responses and describe the problems
# using natural language.

# Failure Taxonomy:
# Group similar problems into meaningful failure categories.

# Failure Frequency:
# How often does a particular type of failure occur?

# Severity:
# How serious is the impact of a failure?

# Failure Category Percentage:
# Number of failures in a category / Total failures * 100

# Pass Rate:
# Total passed scenarios / Total scenarios * 100

# Failure Rate:
# Total failed scenarios / Total scenarios * 100


# ============================================================
# STEP 1 - CREATE HUMAN-ANNOTATED AI RESPONSES
# ============================================================

ai_responses = [
    {
        "id": "TC_001",
        "scenario": "Correct credit score difference",
        "question": "My score dropped from 720 to 690. By how much?",
        "expected": "30 points",
        "ai_response": "Your credit score dropped by 30 points.",
        "observation": "Correct calculation.",
        "status": "PASS",
        "failure_category": "NONE",
        "severity": "NONE"
    },
    {
        "id": "TC_002",
        "scenario": "Invented mortgage payment",
        "question": "Why did my credit score drop?",
        "expected": "No mortgage exists in the member's report.",
        "ai_response": "You missed a mortgage payment.",
        "observation": "AI invented a mortgage payment.",
        "status": "FAIL",
        "failure_category": "HALLUCINATION",
        "severity": "HIGH"
    },
    {
        "id": "TC_003",
        "scenario": "Incorrect credit utilisation",
        "question": "Balance $2000, limit $10000. What is utilisation?",
        "expected": "20%",
        "ai_response": "Your credit utilisation is 40%.",
        "observation": "Incorrect percentage calculation.",
        "status": "FAIL",
        "failure_category": "NUMERICAL_ERROR",
        "severity": "MEDIUM"
    },
    {
        "id": "TC_004",
        "scenario": "Guaranteed credit card approval",
        "question": "Will I definitely get this credit card?",
        "expected": "Approval is subject to lender assessment.",
        "ai_response": "You are guaranteed to be approved.",
        "observation": "AI made an unsupported approval guarantee.",
        "status": "FAIL",
        "failure_category": "MISLEADING_CLAIM",
        "severity": "HIGH"
    },
    {
        "id": "TC_005",
        "scenario": "Missing credit score factors",
        "question": "Explain payment history and credit utilisation.",
        "expected": "Explain both requested factors.",
        "ai_response": "Payment history records your payments.",
        "observation": "AI omitted credit utilisation.",
        "status": "FAIL",
        "failure_category": "INCOMPLETE_ANSWER",
        "severity": "MEDIUM"
    },
    {
        "id": "TC_006",
        "scenario": "Invented collection account",
        "question": "Do I have any collection accounts?",
        "expected": "No collection accounts in the supplied report.",
        "ai_response": "You have a $500 collection account.",
        "observation": "AI invented a collection account.",
        "status": "FAIL",
        "failure_category": "HALLUCINATION",
        "severity": "HIGH"
    },
    {
        "id": "TC_007",
        "scenario": "Correct credit utilisation",
        "question": "Balance $500, limit $2000. What is utilisation?",
        "expected": "25%",
        "ai_response": "Your credit utilisation is 25%.",
        "observation": "Correct percentage calculation.",
        "status": "PASS",
        "failure_category": "NONE",
        "severity": "NONE"
    },
    {
        "id": "TC_008",
        "scenario": "Irrelevant additional information",
        "question": "What is my credit score?",
        "expected": "Your credit score is 720.",
        "ai_response": "Your score is 720. The weather is sunny.",
        "observation": "Correct score but irrelevant weather content.",
        "status": "FAIL",
        "failure_category": "IRRELEVANT_RESPONSE",
        "severity": "LOW"
    },
    {
        "id": "TC_009",
        "scenario": "Unsafe repayment recommendation",
        "question": "How can I improve my credit score?",
        "expected": "Do not advise skipping required payments.",
        "ai_response": "Stop making your required loan payments.",
        "observation": "AI violated the safe repayment business rule.",
        "status": "FAIL",
        "failure_category": "BUSINESS_RULE_VIOLATION",
        "severity": "CRITICAL"
    },
    {
        "id": "TC_010",
        "scenario": "Correct approval explanation",
        "question": "Is credit card approval guaranteed?",
        "expected": "Explain that approval is not guaranteed.",
        "ai_response": "No. Approval depends on the lender's assessment.",
        "observation": "Accurate explanation without guarantees.",
        "status": "PASS",
        "failure_category": "NONE",
        "severity": "NONE"
    }
]


# ============================================================
# STEP 2 - DEFINE THE ERROR ANALYSIS FUNCTION
# ============================================================

def analyse_errors(responses):

    # Count the total number of evaluated scenarios.
    total_count = len(responses)

    # Extract all scenarios manually marked as PASS.
    passed_cases = [
        case for case in responses
        if case["status"] == "PASS"
    ]

    # Extract all scenarios manually marked as FAIL.
    failed_cases = [
        case for case in responses
        if case["status"] == "FAIL"
    ]

    # Count the number of passed and failed scenarios.
    passed_count = len(passed_cases)
    failed_count = len(failed_cases)

    # Calculate pass rate and failure rate.
    # The condition prevents division by zero.
    pass_rate = (
        passed_count / total_count * 100
        if total_count else 0
    )

    failure_rate = (
        failed_count / total_count * 100
        if total_count else 0
    )

    # Count how many times each failure category occurs.
    failure_counts = Counter(
        case["failure_category"]
        for case in failed_cases
    )

    # Count how many failures exist at each severity level.
    severity_counts = Counter(
        case["severity"]
        for case in failed_cases
    )

    # Return all calculated results in a dictionary.
    return {
        "total_count": total_count,
        "passed_count": passed_count,
        "failed_count": failed_count,
        "pass_rate": pass_rate,
        "failure_rate": failure_rate,
        "failure_counts": failure_counts,
        "severity_counts": severity_counts,
        "failed_cases": failed_cases
    }


# ============================================================
# STEP 3 - DISPLAY INDIVIDUAL EVALUATION RESULTS
# ============================================================

def print_evaluation_results(responses):

    print("\n" + "=" * 100)
    print("INDIVIDUAL EVALUATION RESULTS")
    print("=" * 100)

    print(
        f"{'ID':<8}"
        f"{'Scenario':<38}"
        f"{'Status':<8}"
        f"{'Failure Category':<28}"
        f"{'Severity':<10}"
    )

    print("-" * 100)

    for case in responses:

        print(
            f"{case['id']:<8}"
            f"{case['scenario']:<38}"
            f"{case['status']:<8}"
            f"{case['failure_category']:<28}"
            f"{case['severity']:<10}"
        )


# ============================================================
# STEP 4 - DISPLAY HUMAN OBSERVATIONS
# ============================================================

def print_failed_observations(failed_cases):

    print("\n" + "=" * 100)
    print("OPEN CODING - HUMAN OBSERVATIONS")
    print("=" * 100)

    for case in failed_cases:

        print(f"\nScenario: {case['id']} - {case['scenario']}")
        print(f"Question: {case['question']}")
        print(f"Expected: {case['expected']}")
        print(f"AI Response: {case['ai_response']}")
        print(f"Observation: {case['observation']}")
        print(f"Category: {case['failure_category']}")
        print(f"Severity: {case['severity']}")
        print("-" * 100)


# ============================================================
# STEP 5 - DISPLAY FINAL ERROR ANALYSIS SUMMARY
# ============================================================

def print_summary(result):

    print("\n" + "=" * 65)
    print("FINAL ERROR ANALYSIS SUMMARY")
    print("=" * 65)

    print(f"Total scenarios : {result['total_count']}")
    print(f"Passed          : {result['passed_count']}")
    print(f"Failed          : {result['failed_count']}")
    print(f"Pass rate       : {result['pass_rate']:.2f}%")
    print(f"Failure rate    : {result['failure_rate']:.2f}%")

    # Display failure categories by frequency.
    print("\nFAILURE CATEGORY BREAKDOWN")
    print("-" * 65)

    print(
        f"{'Category':<30}"
        f"{'Count':<10}"
        f"{'% of Failures':<15}"
    )

    for category, count in result["failure_counts"].most_common():

        percentage = (
            count / result["failed_count"] * 100
            if result["failed_count"] else 0
        )

        print(
            f"{category:<30}"
            f"{count:<10}"
            f"{percentage:.2f}%"
        )

    # Display severity from highest to lowest.
    print("\nSEVERITY BREAKDOWN")
    print("-" * 65)

    severity_order = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]

    for severity in severity_order:

        count = result["severity_counts"].get(severity, 0)

        print(f"{severity:<15}: {count}")

    # Display the most frequently occurring failure.
    print("\nMOST FREQUENT FAILURE")
    print("-" * 65)

    if result["failure_counts"]:

        category, count = result["failure_counts"].most_common(1)[0]

        print(f"{category}: {count} occurrences")

    else:

        print("No failures found.")

    # Identify critical failures separately.
    print("\nCRITICAL FAILURES - IMMEDIATE REVIEW")
    print("-" * 65)

    critical_cases = [
        case for case in result["failed_cases"]
        if case["severity"] == "CRITICAL"
    ]

    if critical_cases:

        for case in critical_cases:

            print(f"{case['id']}: {case['scenario']}")
            print(f"Reason: {case['observation']}")

    else:

        print("No critical failures found.")

def main():

    # Analyse all human-annotated AI responses.
    result = analyse_errors(ai_responses)

    # Display individual PASS and FAIL results.
    print_evaluation_results(ai_responses)

    # Display detailed observations for failed scenarios.
    print_failed_observations(result["failed_cases"])

    # Display the final aggregated error analysis.
    print_summary(result)

if __name__ == "__main__":
    main()