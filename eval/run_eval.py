"""Retrieval evaluation for the Accounting RAG Assistant.

Runs a fixed set of questions, each labelled with the document that
should answer it, and reports the retrieval hit rate: the share of
questions where the expected document appears in the top-k retrieved
sources. This is a retrieval accuracy check in the spirit of RAG
evaluation frameworks (e.g. RAGAS context recall) - it measures whether
the right source is found, not whether generated wording is perfect.

Usage:
    python eval/run_eval.py [--k 4]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag import AccountingAssistant  # noqa: E402

QUESTIONS_FILE = Path(__file__).resolve().parent / "eval_questions.json"


def run_eval(k: int = 4, assistant: AccountingAssistant | None = None) -> dict:
    """Run the eval set and return a results summary dict."""
    assistant = assistant or AccountingAssistant()
    cases = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    hits = 0
    details = []
    for case in cases:
        results = assistant.retrieve(case["question"], k=k)
        docs = [chunk.document for _score, chunk in results]
        hit = case["expected_doc"] in docs
        hits += hit
        details.append(
            {
                "question": case["question"],
                "expected_doc": case["expected_doc"],
                "retrieved_docs": docs,
                "hit": hit,
            }
        )
    return {
        "total": len(cases),
        "hits": hits,
        "hit_rate": hits / len(cases) if cases else 0.0,
        "k": k,
        "embedder": assistant.embedder.name,
        "store": assistant.store.name,
        "details": details,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()

    summary = run_eval(k=args.k)
    print(f"Embedder: {summary['embedder']}  |  Store: {summary['store']}")
    for detail in summary["details"]:
        mark = "HIT " if detail["hit"] else "MISS"
        print(f"[{mark}] {detail['question']}")
        if not detail["hit"]:
            print(
                f"       expected {detail['expected_doc']}, "
                f"got {detail['retrieved_docs']}"
            )
    print(
        f"\nRetrieval hit rate @ k={summary['k']}: "
        f"{summary['hits']}/{summary['total']} = {summary['hit_rate']:.1%}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
