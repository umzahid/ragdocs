# ragdocs — Design Spec

**Date:** 2026-09-17
**Status:** Approved by user, pending implementation plan

## Purpose

A portfolio project demonstrating a real-world RAG (Retrieval-Augmented
Generation) application: upload personal documents (PDF/Markdown/text) and
ask questions grounded in their content, with cited sources. Sibling
project to `~/projects/ragas` and `~/projects/trulens` (Emumba GenAI
Upskilling learning series), but unlike those two — which build small toy
RAG apps purely as fixtures for an *evaluation* library — this project's
RAG pipeline is the main deliverable.

## Objectives

- Build a working, demoable "chat with your docs" RAG app from
  first-principles components (not a single framework's turnkey chain),
  showing understanding of each RAG stage: ingest, chunk, embed, store,
  retrieve, augment, generate.
- Ship it as its own independent public GitHub repo
  (`github.com/umzahid/ragdocs`), consistent with the `ragas`/`trulens`
  precedent, with a README suitable for a portfolio (setup steps,
  screenshot/GIF).
- Include a lightweight Ragas-based eval script tying back to the
  Ragas/TruLens learning modules, proving the answers are actually
  grounded rather than just plausible-looking.

## Scope

In scope:
- Local file upload (PDF, Markdown, `.txt`) via a Streamlit UI.
- Chunking, embedding (OpenAI `text-embedding-3-small`), and storage in a
  local ChromaDB persistent collection.
- Retrieval-augmented chat with source citations, multi-turn session
  history (in-memory, not persisted across restarts).
- A small fixed-question Ragas eval (`Faithfulness`,
  `ContextPrecision`) run against a sample doc checked into the repo.

Out of scope (YAGNI for this project):
- Multi-user auth, multi-tenant storage, persistence across restarts.
- Reranking, hybrid (keyword + vector) search, or query rewriting.
- A formal pytest suite (consistent with the Ragas/TruLens precedent —
  those are script/notebook-style projects, verified by live execution
  rather than automated tests).
- Non-OpenAI model support (no local/open-source LLM fallback).

## Architecture

```
Streamlit UI (app.py)
   │
   ├── Upload PDFs/Markdown/txt → ingest.py (extract text) → chunk.py (split)
   │                                                              │
   │                                                              ▼
   │                                                    embeddings.py (OpenAI)
   │                                                              │
   │                                                              ▼
   │                                                    store.py (ChromaDB, persisted to ./chroma_db)
   │
   └── Chat box → chat.py: embed query → retrieve top-k from Chroma → build grounded prompt → gpt-4o-mini → answer + cited sources
```

## Components

- **`rag/ingest.py`** — loads PDF (via `pypdf`), Markdown, and `.txt`
  files into raw text + source metadata (filename).
- **`rag/chunk.py`** — splits text into ~800-character chunks with
  ~100-character overlap (`langchain-text-splitters`,
  `RecursiveCharacterTextSplitter`).
- **`rag/embeddings.py`** — thin wrapper around OpenAI
  `text-embedding-3-small`.
- **`rag/store.py`** — ChromaDB persistent collection wrapper: add
  chunks with metadata, similarity search top-k.
- **`rag/chat.py`** — retrieval + prompt template ("answer only from the
  provided context; say you don't know if the answer isn't present") +
  `gpt-4o-mini` chat completion; returns the answer plus which source
  chunks were used.
- **`app.py`** — Streamlit entrypoint: sidebar file uploader + "Process
  documents" button; main pane chat UI with history
  (`st.session_state`) and an expandable "Sources" section under each
  answer.
- **`evals/dataset.py`** — a small fixed Q&A test set (4-5 questions)
  over the checked-in sample doc, including at least one deliberately
  unanswerable question (mirrors the Ragas project's pass/fail teaching
  pattern rather than a flat 100%).
- **`evals/evals.py`** — standalone script scoring the RAG pipeline's
  answers on `Faithfulness` and `ContextPrecision` via Ragas, printing
  an aggregate report.

## Data flow

1. User uploads files → clicks "Process" → text extracted, chunked,
   embedded, stored in Chroma (progress spinner shown).
2. User types a question → query embedded → top-4 chunks retrieved →
   prompt assembled → LLM called → answer rendered with source
   citations (filename + chunk snippet).
3. Chat history persists for the browser session only.

## Error handling

- No documents processed yet → chat input disabled with a prompt to
  upload first.
- Unsupported or empty file → skipped with a visible warning, not a
  crash.
- OpenAI errors (rate limit/quota — the same class of issue hit during
  the TruLens session) → caught and surfaced as a friendly in-chat
  error rather than an unhandled exception.

## Testing

- Manual end-to-end pass: upload a real document, ask an answerable and
  an unanswerable question, confirm grounding behavior and citations
  render correctly.
- `evals/evals.py` run live against the checked-in sample doc + fixed
  question set, with results verified against real Ragas scores (same
  standard as the Ragas/TruLens projects — actually executed, not just
  asserted to work).

## Repo structure

```
ragdocs/
  app.py
  rag/{ingest.py, chunk.py, embeddings.py, store.py, chat.py}
  evals/{dataset.py, evals.py}
  sample_docs/sample.md      # small checked-in doc for demo + eval
  requirements.txt
  .env.example
  .gitignore
  README.md                  # setup steps + screenshot/GIF placeholder
docs/superpowers/specs/      # this spec
```

## Repo / environment notes

- `~/projects/ragdocs` is its own independent git repo (like
  `~/projects/trulens` and `~/projects/ragas`), separate from the outer
  `~/` repo, to keep it a clean standalone push to
  `github.com/umzahid/ragdocs`.
- `.env` will hold `OPENAI_API_KEY`; git-ignored, never read/written
  directly by the assistant (harness blocks `.env*` file tool access —
  use `.env.example` plus single-line `printf`/shell commands for the
  human to populate secrets).
