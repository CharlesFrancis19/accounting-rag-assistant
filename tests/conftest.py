"""Shared fixtures.

Tests pin the TF-IDF embedder and the in-memory store so the suite is
deterministic and runs fully offline, regardless of which optional
packages happen to be installed.
"""

import pytest

from app.embeddings import TfidfEmbedder
from app.rag import AccountingAssistant
from app.store import InMemoryCosineStore


@pytest.fixture(scope="session")
def assistant() -> AccountingAssistant:
    return AccountingAssistant(
        embedder=TfidfEmbedder(),
        store=InMemoryCosineStore(),
    )
