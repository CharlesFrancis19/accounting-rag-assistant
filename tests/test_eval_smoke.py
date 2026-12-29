"""Smoke test: the retrieval eval runs and scores reasonably."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

from run_eval import run_eval  # noqa: E402


def test_eval_smoke(assistant):
    summary = run_eval(k=4, assistant=assistant)
    assert summary["total"] >= 15
    # The knowledge base is small and the questions are written against
    # it, so retrieval should find the expected document most of the
    # time. The full, exact hit rate is reported by eval/run_eval.py.
    assert summary["hit_rate"] >= 0.8
