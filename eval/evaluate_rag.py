"""Automated evaluation harness for CiteGraph RAG."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path when invoked as `python eval/evaluate_rag.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RELEVANCE_DISTANCE_THRESHOLD, TOP_K, get_google_api_key
from src.graph import retrieve_documents, run_rag

DEFAULT_TEST_FILE = PROJECT_ROOT / "eval" / "test_questions.json"


def _load_test_cases(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list) or not data:
        raise ValueError("Evaluation dataset must be a non-empty JSON list.")
    return data


def _check_retrieval_hit(
    retrieved_docs: list[dict[str, Any]],
    expected_pages: list[int],
    expected_keywords: list[str],
) -> bool:
    """Return True if at least one top-K chunk matches an expected page and keyword."""
    if not retrieved_docs:
        return False
    pages_found = {int(doc["page"]) for doc in retrieved_docs}
    combined_text = " ".join(doc["content"].lower() for doc in retrieved_docs)

    page_match = not expected_pages or any(p in pages_found for p in expected_pages)
    keyword_match = not expected_keywords or any(
        kw.lower() in combined_text for kw in expected_keywords
    )
    return page_match and keyword_match


def _evaluate_retrieval_only(case: dict[str, Any]) -> dict[str, Any]:
    start = time.perf_counter()
    docs = retrieve_documents(case["question"], k=TOP_K)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    kept_docs = [doc for doc in docs if doc["score"] <= RELEVANCE_DISTANCE_THRESHOLD]
    fallback_triggered = len(kept_docs) == 0
    best_score = min((d["score"] for d in docs), default=float("inf"))

    hit: bool | None = None
    if case["answerable"]:
        hit = _check_retrieval_hit(
            docs,
            case.get("expected_pages", []),
            case.get("expected_keywords", []),
        )

    fallback_correct = (
        fallback_triggered if not case["answerable"] else not fallback_triggered
    )
    return {
        "id": case["id"],
        "answerable": case["answerable"],
        "hit": hit,
        "cited": None,
        "fallback_triggered": fallback_triggered,
        "fallback_correct": fallback_correct,
        "best_l2_sq": round(best_score, 3),
        "latency_ms": latency_ms,
    }


def _evaluate_full(case: dict[str, Any]) -> dict[str, Any]:
    result = run_rag(case["question"], mode="cited_qa")
    docs = result.get("retrieved_docs", [])
    fallback_triggered = bool(result.get("fallback_triggered", False))
    citations = result.get("citations", [])
    best_score = min((d["score"] for d in docs), default=float("inf"))

    hit: bool | None = None
    cited: bool | None = None
    if case["answerable"]:
        hit = _check_retrieval_hit(
            docs,
            case.get("expected_pages", []),
            case.get("expected_keywords", []),
        )
        cited = len(citations) > 0

    fallback_correct = (
        fallback_triggered if not case["answerable"] else not fallback_triggered
    )
    return {
        "id": case["id"],
        "answerable": case["answerable"],
        "hit": hit,
        "cited": cited,
        "fallback_triggered": fallback_triggered,
        "fallback_correct": fallback_correct,
        "best_l2_sq": round(best_score, 3),
        "latency_ms": float(result.get("latency_ms", 0.0)),
    }


def _print_report(rows: list[dict[str, Any]], retrieval_only: bool) -> None:
    mode_label = "RETRIEVAL-ONLY" if retrieval_only else "FULL END-TO-END"
    print(f"\n=== CiteGraph RAG Evaluation ({mode_label}) ===")
    print(
        f"{'ID':<4} {'Type':<12} {'Hit@4':<7} {'Cited':<7} "
        f"{'Fallback':<10} {'FB OK':<7} {'Best L2²':<9} {'Latency (ms)':>12}"
    )
    print("-" * 76)
    for row in rows:
        q_type = "Answerable" if row["answerable"] else "Out-of-scope"
        hit_str = "-" if row["hit"] is None else ("PASS" if row["hit"] else "FAIL")
        cited_str = "-" if row["cited"] is None else ("YES" if row["cited"] else "NO")
        fb_str = "YES" if row["fallback_triggered"] else "NO"
        fb_ok_str = "PASS" if row["fallback_correct"] else "FAIL"
        print(
            f"{row['id']:<4} {q_type:<12} {hit_str:<7} {cited_str:<7} "
            f"{fb_str:<10} {fb_ok_str:<7} {row['best_l2_sq']:<9.3f} {row['latency_ms']:>12.2f}"
        )

    answerable_rows = [r for r in rows if r["answerable"]]
    hit_rate = (
        100.0 * sum(1 for r in answerable_rows if r["hit"]) / len(answerable_rows)
        if answerable_rows
        else 0.0
    )
    fallback_acc = 100.0 * sum(1 for r in rows if r["fallback_correct"]) / len(rows)
    avg_latency = sum(r["latency_ms"] for r in rows) / len(rows)

    print("-" * 76)
    print(f"Retrieval Hit@{TOP_K} (%) : {hit_rate:.1f}% ({sum(1 for r in answerable_rows if r['hit'])}/{len(answerable_rows)})")
    if not retrieval_only:
        cited_count = sum(1 for r in answerable_rows if r["cited"])
        citation_rate = 100.0 * cited_count / len(answerable_rows) if answerable_rows else 0.0
        print(f"Citation Rate (%)      : {citation_rate:.1f}% ({cited_count}/{len(answerable_rows)})")
    print(f"Fallback Accuracy (%)  : {fallback_acc:.1f}% ({sum(1 for r in rows if r['fallback_correct'])}/{len(rows)})")
    print(f"Average Latency (ms)   : {avg_latency:.2f} ms")
    print()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate CiteGraph RAG retrieval, citation grounding, and fallback behavior."
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_TEST_FILE),
        help="Path to test_questions.json.",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run retrieval + distance-threshold fallback checks without calling Gemini.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cases = _load_test_cases(Path(args.dataset))
    retrieval_only = args.retrieval_only

    if not retrieval_only and not get_google_api_key():
        print(
            "GOOGLE_API_KEY not configured; falling back to --retrieval-only mode.\n"
            "Set GOOGLE_API_KEY in .env to run full end-to-end generation evaluation."
        )
        retrieval_only = True

    rows = [
        _evaluate_retrieval_only(case) if retrieval_only else _evaluate_full(case)
        for case in cases
    ]
    _print_report(rows, retrieval_only=retrieval_only)


if __name__ == "__main__":
    main()
