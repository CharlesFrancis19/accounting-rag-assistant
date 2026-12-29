"""Load the knowledge base from disk and chunk it."""

from __future__ import annotations

from pathlib import Path

from app.chunking import Chunk, chunk_document

DEFAULT_KB_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"


def load_chunks(kb_dir: Path | str | None = None) -> list[Chunk]:
    """Read every markdown file in *kb_dir* and return its chunks."""
    directory = Path(kb_dir) if kb_dir is not None else DEFAULT_KB_DIR
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        chunks.extend(chunk_document(path.name, text))
    if not chunks:
        raise FileNotFoundError(f"No markdown documents found in {directory}")
    return chunks
