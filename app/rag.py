"""The AccountingAssistant: retrieval plus cited answer composition."""

from __future__ import annotations

import re
from pathlib import Path

from app.chunking import Chunk
from app.embeddings import BaseEmbedder, get_embedder, tokenize
from app.knowledge import load_chunks
from app.store import BaseVectorStore, get_store
from app import llm


class AccountingAssistant:
    """Answers accounting questions from the knowledge base, with sources.

    Parameters let tests (and users) pin the embedding and storage
    backends; by default both auto-select the best available option.
    """

    def __init__(
        self,
        kb_dir: Path | str | None = None,
        embedder: BaseEmbedder | None = None,
        store: BaseVectorStore | None = None,
    ) -> None:
        self.embedder = embedder or get_embedder()
        self.store = store or get_store()
        self.chunks = load_chunks(kb_dir)
        texts = [c.text for c in self.chunks]
        self.embedder.fit(texts)
        self.store.add(self.embedder.embed(texts), self.chunks)

    # -- retrieval -----------------------------------------------------

    def retrieve(self, question: str, k: int = 4) -> list[tuple[float, Chunk]]:
        """Return the top-k (score, chunk) matches for *question*."""
        query_vector = self.embedder.embed([question])[0]
        return self.store.search(query_vector, k)

    # -- answering -----------------------------------------------------

    def ask(self, question: str, k: int = 4) -> dict:
        """Answer *question*; returns {"answer": str, "sources": [...]}."""
        results = self.retrieve(question, k)
        sources = [
            {
                "document": chunk.document,
                "chunk": chunk.index + 1,
                "score": round(score, 4),
                "text": chunk.text,
            }
            for score, chunk in results
        ]
        if not results:
            return {
                "answer": "I could not find anything in the knowledge base "
                "that covers that question.",
                "sources": [],
            }

        provider = llm.llm_configured()
        if provider:
            try:
                answer = llm.generate_answer(
                    provider, question, [c for _, c in results]
                )
                citations = "; ".join(
                    f"[{s['document']}, chunk {s['chunk']}]" for s in sources
                )
                return {
                    "answer": f"{answer}\n\nSources: {citations}",
                    "sources": sources,
                }
            except Exception:
                pass  # fall through to extractive mode

        answer = self._extractive_answer(question, results)
        return {"answer": answer, "sources": sources}

    @staticmethod
    def _extractive_answer(
        question: str, results: list[tuple[float, Chunk]]
    ) -> str:
        """Compose an answer from the best sentences in the top chunks.

        Sentences are scored by how many question terms they contain
        (counting each term once), so the answer leads with the passage
        text most relevant to the question. Every selected sentence is
        followed by its citation.
        """
        # Ignore filler words so sentence scoring keys on content terms.
        stopwords = {
            "what", "is", "the", "a", "an", "of", "in", "on", "for",
            "how", "does", "do", "when", "can", "are", "should", "must",
            "and", "or", "to", "it", "its", "be", "by",
        }
        question_terms = set(tokenize(question)) - stopwords
        scored: list[tuple[int, int, str, Chunk]] = []
        for rank, (_score, chunk) in enumerate(results):
            # Drop markdown heading lines so they do not swallow the
            # first real sentence of a chunk.
            text = re.sub(r"^#.*$", "", chunk.text, flags=re.M)
            sentences = re.split(r"(?<=[.!?])\s+", text.strip())
            for sentence in sentences:
                sentence = sentence.strip()
                # Skip fragments: chunk-overlap tails start mid-sentence
                # with a lowercase letter and read badly in an answer.
                if not sentence or sentence[0].islower():
                    continue
                overlap = len(question_terms & set(tokenize(sentence)))
                scored.append((overlap, rank, sentence, chunk))
        scored.sort(key=lambda item: (-item[0], item[1]))
        # Only sentences that share at least one term with the question
        # are evidence; if none do, keep the top chunk's lead sentence.
        relevant = [item for item in scored if item[0] > 0]
        scored = relevant if relevant else scored[:1]

        picked: list[tuple[str, Chunk]] = []
        seen_docs = set()
        for _overlap, _rank, sentence, chunk in scored:
            if len(picked) >= 4:
                break
            if sentence in [s for s, _ in picked]:
                continue
            # Favour breadth: at most two sentences per document.
            if sum(1 for _, c in picked if c.document == chunk.document) >= 2:
                continue
            picked.append((sentence, chunk))
            seen_docs.add(chunk.document)

        lines = [
            f"{sentence} [{chunk.document}, chunk {chunk.index + 1}]"
            for sentence, chunk in picked
        ]
        return "\n".join(lines)
