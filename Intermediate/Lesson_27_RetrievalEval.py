"""
Lesson 27: RAG Retrieval Evaluation

Retrieval Evaluation = Measure whether a retrieval
system finds the correct supporting documents.

MEMORY CHEAT SHEET:
    Precision@K = How correct were my top K selections?
    Recall@K = How much relevant information did I find?
    RR = How quickly did I find the first relevant result?
    MRR = Average RR across customer queries.
    NDCG = Did I put the most relevant documents first?

Run:
    python Intermediate/Lesson_27_RetrievalEval.py

Live AI calls: 3

This lesson uses an LLM-based retriever, not a vector
database or embedding-based search engine.
"""

import json
import sys
from math import log2
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from llm_adapter import ask_model


PROVIDER = "claude"
MODEL = None
K = 2

DATASET_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "credit_knowledge_base_v1.json"
)

# Human-defined relevance judgments.
# Grade 3 = highly relevant.
# Grade 2 = relevant.
# Grade 1 = somewhat relevant.
# Missing document IDs receive grade 0.

CASES = [
    {
        "id": "RAG001",
        "query": "Why is my mortgage missing from my report?",
        "relevance": {
            "DOC001": 3,
            "DOC002": 1,
            "DOC003": 2,
        },
    },
    {
        "id": "RAG002",
        "query": "Will a soft search affect my credit score?",
        "relevance": {
            "DOC004": 3,
        },
    },
    {
        "id": "RAG003",
        "query": "Does my eligibility estimate guarantee approval?",
        "relevance": {
            "DOC006": 3,
        },
    },
]


def load_knowledge_base():
    """Load the synthetic document catalogue."""

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def select_document_ids_with_llm(query, documents, k):
    """Use a live LLM to select ranked document IDs."""

    prompt = f"""
You are a document retrieval system.

Select up to {k} documents relevant to the question.
Rank the most relevant document first.

Question:
{query}

Available documents:
{json.dumps(documents)}

Return only a JSON array of document IDs.
Do not invent document IDs.
Do not include Markdown code fences.
"""

    llm_reply = ask_model(prompt, PROVIDER, MODEL)

    retrieved_doc_ids = json.loads(llm_reply)

    # Check that the reply is a JSON list, not an object or plain text.
    if not isinstance(retrieved_doc_ids, list):
        raise ValueError("Expected a JSON array")

    # Check that every document ID in the list is a string.
    if not all(isinstance(doc_id, str) for doc_id in retrieved_doc_ids):
        raise ValueError("Document IDs must be strings")

    return retrieved_doc_ids


def calculate_dcg(relevance_grades):
    """Calculate position-discounted relevance."""

    total = 0.0

    for rank, grade in enumerate(relevance_grades, start=1):
        gain = 2 ** grade - 1
        discount = log2(rank + 1)
        total += gain / discount

    return total


def evaluate_retrieval(retrieved_doc_ids, relevance, k):
    """Calculate retrieval metrics for one query."""

    if k <= 0:
        raise ValueError("K must be positive")

    if len(retrieved_doc_ids) != len(set(retrieved_doc_ids)):
        raise ValueError("Duplicate document IDs")

    # The set of document IDs a human marked as relevant (grade above 0).
    # relevance looks like {"DOC001": 3, "DOC002": 1, "DOC003": 2}.
    # The loop takes each (doc_id, grade) pair from that dictionary:
    # doc_id is the key (the document ID) and grade is its human score.
    # Only IDs with a score above 0 are kept, giving {"DOC001", ...}.
    relevant_doc_ids = {
        doc_id
        for doc_id, grade in relevance.items()
        if grade > 0
    }

    top_k_doc_ids = retrieved_doc_ids[:k]

    matched_doc_ids = set(top_k_doc_ids) & relevant_doc_ids

    # Precision@K = correctness of top K positions.
    precision = len(matched_doc_ids) / k

    # Recall@K = coverage of all relevant documents.
    recall = (
        len(matched_doc_ids) / len(relevant_doc_ids)
        if relevant_doc_ids else 0.0
    )

    # Reciprocal Rank = first relevant position.
    reciprocal_rank = 0.0

    for rank, doc_id in enumerate(top_k_doc_ids, start=1):
        if doc_id in relevant_doc_ids:
            reciprocal_rank = 1 / rank
            break

    # Convert retrieved IDs into relevance grades.
    retrieved_grades = [
        relevance.get(doc_id, 0)
        for doc_id in top_k_doc_ids
    ]

    # Construct the ideal top K ranking.
    ideal_grades = sorted(
        relevance.values(),
        reverse=True,
    )[:k]

    dcg = calculate_dcg(retrieved_grades)
    idcg = calculate_dcg(ideal_grades)

    ndcg = dcg / idcg if idcg else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "rr": reciprocal_rank,
        "ndcg": ndcg,
        "missed": sorted(relevant_doc_ids - set(top_k_doc_ids)),
    }


def main():
    """Run live retrieval evaluations."""

    documents = load_knowledge_base()

    known_ids = {doc["id"] for doc in documents}

    results = []

    for case in CASES:

        try:
            retrieved_doc_ids = select_document_ids_with_llm(
                case["query"], documents, K
            )

            if len(retrieved_doc_ids) > K:
                raise ValueError("Too many documents returned")

            # The LLM may invent IDs that are not in the knowledge base.
            # Turn the list into a set and check every returned ID exists
            # in known_ids. Any ID not in known_ids makes the check fail.
            if not set(retrieved_doc_ids).issubset(known_ids):
                raise ValueError("Unknown document ID")

            metrics = evaluate_retrieval(
                retrieved_doc_ids, case["relevance"], K
            )

            # Fictional acceptance criteria for this lab.
            passed = (
                metrics["precision"] >= 0.5
                and metrics["ndcg"] >= 0.8
            )

            results.append({
                "id": case["id"],
                "retrieved_doc_ids": retrieved_doc_ids,
                "metrics": metrics,
                "status": "PASS" if passed else "FAIL",
                "error": None if passed else "Below threshold",
            })

        except Exception as exc:
            results.append({
                "id": case["id"],
                "status": "ERROR",
                "error": str(exc),
            })

    print("\nFINAL RETRIEVAL EVALUATION SUMMARY")

    for result in results:
        print(result)

    completed = [
        result for result in results
        if "metrics" in result
    ]

    if completed:
        mrr = sum(
            result["metrics"]["rr"]
            for result in completed
        ) / len(completed)

        print(f"\nMRR@{K}: {mrr:.4f}")

    print(f"Completed: {len(completed)}/{len(results)}")


if __name__ == "__main__":
    main()