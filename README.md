# Accounting RAG Assistant

A retrieval-augmented generation (RAG) assistant that answers accounting
questions from a small built-in knowledge base and **cites the source
document and chunk behind every answer**.

The knowledge base is a set of original, plain-English documents covering
New Zealand accounting basics: GST (15% rate, $60,000 registration
threshold, returns and accounting bases), tax invoice requirements, the
chart of accounts, depreciation, payroll and PAYE, accounts payable and
receivable, the profit and loss statement, the balance sheet, bank
reconciliation (including Xero-style bank feeds), and the cash flow
statement.

## How it works

```
knowledge_base/*.md
        |
   chunking (paragraph/sentence boundaries, ~700 chars, with overlap)
        |
   embeddings  --->  vector store  --->  top-k retrieval
        |                                  |
        +---------->  answer composition <-+
                     (extractive by default,
                      optional LLM generation)
```

1. **Chunking** (`app/chunking.py`) — documents are split on paragraph
   and sentence boundaries into chunks of about 700 characters, with the
   tail of each chunk repeated at the start of the next so context is
   not lost at boundaries.
2. **Embeddings** (`app/embeddings.py`) — two backends behind one
   interface, auto-selected at runtime:
   - `sentence-transformers` (`all-MiniLM-L6-v2`) when the package is
     installed and the model can be loaded;
   - a dependency-light **TF-IDF embedder** (NumPy) that always works
     offline and is the fallback.
3. **Vector store** (`app/store.py`) — FAISS inner-product index when
   FAISS is installed, otherwise a NumPy in-memory cosine store. All
   vectors are L2-normalised, so inner product equals cosine similarity.
4. **Answering** (`app/rag.py`) — by default the assistant runs in
   **extractive mode**: it retrieves the top-k chunks, picks the
   sentences most relevant to the question, and composes an answer where
   every sentence is followed by its citation, e.g.
   `[01-gst-basics.md, chunk 1]`. No API key and no internet connection
   are needed.

### Optional: generative answers with an LLM

Set an API key and choose a provider, and answers are instead generated
by a model using the retrieved passages as its only context:

```bash
export OPENAI_API_KEY=...        # or ANTHROPIC_API_KEY=...
export ACCOUNTING_RAG_LLM=openai # or: anthropic
```

If the API call fails for any reason, the assistant falls back to
extractive mode automatically.

## Running it

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt

# Command line
.venv/bin/python -m app "What is the GST rate in New Zealand?"

# API service
.venv/bin/uvicorn app.api:app --reload
curl -X POST localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "How does bank reconciliation work?"}'
```

`POST /ask` returns:

```json
{
  "answer": "Goods and Services Tax (GST) is a tax of 15% ... [01-gst-basics.md, chunk 1]",
  "sources": [
    {"document": "01-gst-basics.md", "chunk": 1, "score": 0.2445, "text": "..."}
  ]
}
```

Force a backend with `RAG_EMBEDDER=tfidf` (or `sentence-transformers`)
and `RAG_STORE=faiss` (or `memory`).

Optional neural embeddings and FAISS:

```bash
.venv/bin/pip install -r requirements-optional.txt
```

## Tests and evaluation

```bash
.venv/bin/python -m pytest        # test suite
.venv/bin/python eval/run_eval.py # retrieval evaluation
```

**Results from the development sandbox (Python 3.12):**

- Test suite: **16/16 passing** — chunking behaviour, retrieval
  relevance (GST, PAYE and depreciation questions each retrieve their
  document), citation presence in answers, FastAPI response shape via
  `TestClient`, and an eval smoke test.
- Retrieval evaluation: **18/18 questions (100% hit rate at k=4)**,
  where a "hit" means the document labelled as the right source for a
  question appears in the top-4 retrieved sources. This is a retrieval
  accuracy check in the spirit of RAG evaluation frameworks such as
  RAGAS (context recall); it measures source-finding, not generated
  wording. The eval questions live in `eval/eval_questions.json` and can
  be extended.
- Backends verified in the sandbox: the TF-IDF embedder with both the
  in-memory store and FAISS. The sentence-transformers backend is
  implemented and auto-selected when the model can be downloaded; in
  this sandbox the Hugging Face model download was unreachable, so the
  neural path itself is not part of the verified numbers above.

## Project layout

```
app/
  chunking.py    document -> overlapping chunks
  embeddings.py  TF-IDF + sentence-transformers embedders
  store.py       FAISS + in-memory cosine vector stores
  knowledge.py   knowledge base loading
  rag.py         retrieval + cited answer composition
  llm.py         optional OpenAI / Anthropic generation
  api.py         FastAPI service (POST /ask, GET /health)
  __main__.py    CLI entry point
knowledge_base/  12 original markdown documents (NZ accounting basics)
eval/            labelled questions + retrieval hit-rate runner
tests/           pytest suite (deterministic, fully offline)
```

## Next steps

- Plug in an LLM API key for generative, conversational answers.
- Grow the knowledge base (income tax, provisional tax, company
  compliance) and the eval set alongside it.
- Add hybrid search (BM25 + dense) and a reranker for larger corpora.
- Persist the FAISS index to disk instead of rebuilding on start-up.

## Honest limitations

- The knowledge base is introductory material written for this project;
  it is not tax advice, and figures such as thresholds should be checked
  against current Inland Revenue guidance before being relied on.
- Extractive answers quote source sentences rather than paraphrasing,
  so answers read as cited excerpts, not conversation.
