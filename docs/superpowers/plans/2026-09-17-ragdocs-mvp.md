# ragdocs MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a working Streamlit "chat with your documents" RAG app (ragdocs) — upload PDF/Markdown/text files, ask grounded questions with cited sources, plus a Ragas-based eval script proving the answers are actually grounded.

**Architecture:** A small `rag/` package implements each RAG stage as an independent module (ingest → chunk → embed → store → chat), consumed by a Streamlit `app.py` for the UI and an `evals/evals.py` script for offline evaluation. ChromaDB persists vectors locally; OpenAI provides embeddings and generation.

**Tech Stack:** Python 3.11, Streamlit, OpenAI SDK (`text-embedding-3-small` + `gpt-4o-mini`), ChromaDB (persistent client), `pypdf`, `langchain-text-splitters`, Ragas (`Faithfulness`, `ContextPrecisionWithoutReference`), pandas.

**Spec:** `docs/superpowers/specs/2026-09-17-ragdocs-design.md` (architecture, scope, error handling, repo structure) — the human-centered UX design (personas, journeys, screen layout, color/typography system) discussed in chat on 2026-09-17 is folded into Task 7's implementation notes below.

## Global Constraints

- Python 3.11 venv, not the system default — ChromaDB's native dependencies lag behind newest CPython (established precedent: `~/projects/trulens`).
- `ragas[all]>=0.3.0` combined with `langchain-community<0.4` — newer `langchain-community` (0.4.x) removes a module `ragas` imports unconditionally, causing `ModuleNotFoundError` on plain `import ragas` (verified bug and fix in `~/projects/ragas`).
- Chunking: 800-character chunks, 100-character overlap (spec: Components).
- Retrieval: top-4 chunks per query (spec: Data flow).
- Embedding model: OpenAI `text-embedding-3-small`. Chat model: OpenAI `gpt-4o-mini`.
- No pytest suite (spec: Testing, explicitly out of scope) — verification steps below use direct script/manual execution instead of automated tests, consistent with the Ragas/TruLens precedent of live-execution verification.
- `.env` holds `OPENAI_API_KEY`; git-ignored; never read or written directly by the assistant — use `.env.example` plus a `cp`/`printf` shell command for the human to populate it.
- `~/projects/ragdocs` is its own independent git repo (already initialized; first commit `fe990a4` added the design spec). Commit after every task.

---

## File Structure

```
ragdocs/
  .streamlit/config.toml
  app.py
  rag/__init__.py
  rag/ingest.py
  rag/chunk.py
  rag/embeddings.py
  rag/store.py
  rag/chat.py
  evals/__init__.py
  evals/dataset.py
  evals/evals.py
  sample_docs/sample.md
  requirements.txt
  .env.example
  .gitignore
  README.md
```

---

### Task 1: Project scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `.streamlit/config.toml`
- Create: `rag/__init__.py`
- Create: `evals/__init__.py`

**Interfaces:**
- Consumes: nothing (first task)
- Produces: an activatable Python 3.11 venv with all dependencies importable; `rag` and `evals` as empty packages later tasks fill in

- [x] **Step 1: Check for Python 3.11**

Run: `python3.11 --version`
Expected: prints `Python 3.11.x`. If missing on macOS: `brew install python@3.11`, then re-run the check.

- [x] **Step 2: Create the venv**

Run:
```bash
cd ~/projects/ragdocs
python3.11 -m venv .venv
source .venv/bin/activate
```

- [x] **Step 3: Write `requirements.txt`**

```
streamlit>=1.38,<2
openai>=1.40,<2
chromadb>=0.5,<1
pypdf>=4.0,<5
langchain-text-splitters>=0.3,<0.4
ragas[all]>=0.3.0,<0.5
langchain-community<0.4
python-dotenv>=1.0,<2
pandas>=2.0,<3
```

- [x] **Step 4: Write `.env.example`**

```
OPENAI_API_KEY=your-openai-api-key-here
```

- [x] **Step 5: Write `.gitignore`**

```
.venv/
__pycache__/
*.pyc
.env
chroma_db/
.streamlit/secrets.toml
.DS_Store
evals/logs/
```

- [x] **Step 6: Write `.streamlit/config.toml`**

```toml
[theme]
base = "dark"
primaryColor = "#22C55E"
backgroundColor = "#0F172A"
secondaryBackgroundColor = "#1E293B"
textColor = "#F8FAFC"
font = "monospace"
```

This encodes the approved design system's "Developer Tool / IDE" dark palette. Streamlit's `theme.font` only accepts `"sans serif"`, `"serif"`, or `"monospace"` as of the pinned version — `"monospace"` is the closest match to the design's JetBrains-Mono-flavored dev-tool mood without guessing at unverified custom-font-loading APIs.

- [x] **Step 7: Create empty package files**

```bash
mkdir -p rag evals sample_docs
touch rag/__init__.py evals/__init__.py
```

- [x] **Step 8: Install dependencies and verify imports**

Run:
```bash
pip install -r requirements.txt
python -c "import streamlit, openai, chromadb, pypdf, langchain_text_splitters, ragas, dotenv, pandas; print('ok')"
```
Expected: prints `ok` with no `ModuleNotFoundError` (this specifically catches the known `ragas`/`langchain-community` import bug preemptively).

- [x] **Step 9: Commit**

```bash
git add requirements.txt .env.example .gitignore .streamlit/config.toml rag/__init__.py evals/__init__.py
git commit -m "Scaffold ragdocs project: deps, env template, theme config"
```

---

### Task 2: Document ingestion

**Files:**
- Create: `rag/ingest.py`

**Interfaces:**
- Consumes: nothing (raw filename + bytes, provided by the Streamlit uploader in Task 7)
- Produces: `IngestedDocument(source: str, text: str)` dataclass, `UnsupportedFileType(Exception)`, `SUPPORTED_EXTENSIONS: set[str]`, `load_document(filename: str, file_bytes: bytes) -> IngestedDocument`

- [x] **Step 1: Write `rag/ingest.py`**

```python
import io
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}


class UnsupportedFileType(Exception):
    pass


@dataclass
class IngestedDocument:
    source: str
    text: str


def load_document(filename: str, file_bytes: bytes) -> IngestedDocument:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileType(f"Unsupported file type: {suffix or '(none)'}")
    if suffix == ".pdf":
        text = _extract_pdf_text(file_bytes)
    else:
        text = file_bytes.decode("utf-8", errors="ignore")
    return IngestedDocument(source=filename, text=text)


def _extract_pdf_text(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages)
```

- [x] **Step 2: Write and run a verification script**

Run:
```bash
python -c "
from rag.ingest import load_document, UnsupportedFileType

doc = load_document('notes.md', b'# Hello\nWorld')
assert doc.source == 'notes.md'
assert 'Hello' in doc.text

try:
    load_document('image.png', b'not-a-real-image')
    raise SystemExit('expected UnsupportedFileType, got nothing')
except UnsupportedFileType:
    pass

print('ingest ok')
"
```
Expected: prints `ingest ok`.

- [x] **Step 3: Commit**

```bash
git add rag/ingest.py
git commit -m "Add document ingestion for PDF, Markdown, and text files"
```

---

### Task 3: Chunking

**Files:**
- Create: `rag/chunk.py`

**Interfaces:**
- Consumes: `IngestedDocument.text` (str) from Task 2
- Produces: `CHUNK_SIZE`, `CHUNK_OVERLAP`, `chunk_text(text: str) -> list[str]`

- [x] **Step 1: Write `rag/chunk.py`**

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def chunk_text(text: str) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_text(text)
```

- [x] **Step 2: Write and run a verification script**

Run:
```bash
python -c "
from rag.chunk import chunk_text

chunks = chunk_text('word ' * 1000)
assert len(chunks) > 1
assert all(len(c) <= 800 for c in chunks)
print(f'chunk ok: {len(chunks)} chunks')
"
```
Expected: prints `chunk ok: N chunks` with N > 1.

- [x] **Step 3: Commit**

```bash
git add rag/chunk.py
git commit -m "Add text chunking with overlap"
```

---

### Task 4: Embeddings

**Files:**
- Create: `rag/embeddings.py`

**Interfaces:**
- Consumes: `OPENAI_API_KEY` from environment
- Produces: `EMBEDDING_MODEL`, `embed_texts(texts: list[str]) -> list[list[float]]`

- [x] **Step 1: Write `rag/embeddings.py`**

```python
import os

from openai import OpenAI

EMBEDDING_MODEL = "text-embedding-3-small"


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]
```

- [x] **Step 2: Populate `.env` and verify with a real API call**

Tell the human to run (do not do this yourself — `.env*` files are off-limits to direct read/write):
```bash
cp .env.example .env
```
Then have them fill in their real key in `.env` with an editor.

Run:
```bash
python -c "
from dotenv import load_dotenv
load_dotenv()
from rag.embeddings import embed_texts

vectors = embed_texts(['hello world'])
assert len(vectors) == 1
assert len(vectors[0]) == 1536
print('embeddings ok')
"
```
Expected: prints `embeddings ok`. If it fails with an auth error, confirm `.env` has a real `OPENAI_API_KEY`.

- [x] **Step 3: Commit**

```bash
git add rag/embeddings.py
git commit -m "Add OpenAI embeddings wrapper"
```

---

### Task 5: Vector store

**Files:**
- Create: `rag/store.py`

**Interfaces:**
- Consumes: `chunks: list[str]` (Task 3), `vectors: list[list[float]]` (Task 4)
- Produces: `PERSIST_DIR`, `COLLECTION_NAME`, `get_collection(reset: bool = False)`, `add_chunks(collection, source: str, chunks: list[str], vectors: list[list[float]]) -> None`, `query(collection, query_embedding: list[float], top_k: int = 4) -> list[dict]` where each result dict has keys `text`, `source`, `chunk_index`

- [x] **Step 1: Write `rag/store.py`**

```python
import chromadb

PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "ragdocs"


def get_collection(reset: bool = False):
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    return client.get_or_create_collection(COLLECTION_NAME)


def add_chunks(collection, source: str, chunks: list[str], vectors: list[list[float]]) -> None:
    ids = [f"{source}::{i}" for i in range(len(chunks))]
    metadatas = [{"source": source, "chunk_index": i} for i in range(len(chunks))]
    collection.add(ids=ids, documents=chunks, embeddings=vectors, metadatas=metadatas)


def query(collection, query_embedding: list[float], top_k: int = 4) -> list[dict]:
    results = collection.query(query_embeddings=[query_embedding], n_results=top_k)
    matches = []
    for doc, metadata in zip(results["documents"][0], results["metadatas"][0]):
        matches.append({"text": doc, "source": metadata["source"], "chunk_index": metadata["chunk_index"]})
    return matches
```

`reset=True` deletes and recreates the collection before adding new chunks — this is a single-user demo tool, so re-processing documents replaces the index rather than accumulating duplicate chunks across runs.

- [x] **Step 2: Write and run a verification script**

This uses fake 3-dimensional vectors (no OpenAI call needed — ChromaDB doesn't validate embeddings against any external model, only that dimensions are consistent within a collection):

```bash
python -c "
from rag.store import get_collection, add_chunks, query

collection = get_collection(reset=True)
add_chunks(collection, 'doc.txt', ['chunk one', 'chunk two'], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

results = query(collection, [1.0, 0.0, 0.0], top_k=1)
assert len(results) == 1
assert results[0]['text'] == 'chunk one'
assert results[0]['source'] == 'doc.txt'
assert results[0]['chunk_index'] == 0
print('store ok')
"
```
Expected: prints `store ok`.

- [x] **Step 3: Commit**

```bash
git add rag/store.py
git commit -m "Add ChromaDB persistent vector store wrapper"
```

---

### Task 6: Retrieval + generation

**Files:**
- Create: `rag/chat.py`

**Interfaces:**
- Consumes: `store.query()` (Task 5), `embeddings.embed_texts()` (Task 4)
- Produces: `RagError(Exception)`, `CHAT_MODEL`, `TOP_K`, `SYSTEM_PROMPT`, `ask(collection, question: str) -> dict` returning `{"answer": str, "sources": list[dict]}`

- [x] **Step 1: Write `rag/chat.py`**

```python
import os

from openai import OpenAI

from rag import embeddings, store

CHAT_MODEL = "gpt-4o-mini"
TOP_K = 4

SYSTEM_PROMPT = (
    "Answer the question using only the context provided below. "
    "If the answer isn't in the context, say you don't know. "
    "Do not use outside knowledge."
)


class RagError(Exception):
    pass


def ask(collection, question: str) -> dict:
    query_embedding = embeddings.embed_texts([question])[0]
    matches = store.query(collection, query_embedding, top_k=TOP_K)
    context = "\n\n".join(f"[{i + 1}] {m['text']}" for i, m in enumerate(matches))
    prompt = f"Context:\n{context}\n\nQuestion: {question}"
    try:
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        response = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
    except Exception as exc:
        raise RagError(str(exc)) from exc
    answer = response.choices[0].message.content
    return {"answer": answer, "sources": matches}
```

- [x] **Step 2: Write and run a verification script (requires a real `OPENAI_API_KEY` in `.env`)**

```bash
python -c "
from dotenv import load_dotenv
load_dotenv()
from rag.store import get_collection, add_chunks
from rag.embeddings import embed_texts
from rag.chat import ask

collection = get_collection(reset=True)
text = 'The sky is blue outside today.'
add_chunks(collection, 'sky.txt', [text], embed_texts([text]))

result = ask(collection, 'What color is the sky?')
assert 'blue' in result['answer'].lower()
assert result['sources'][0]['source'] == 'sky.txt'
print('chat ok:', result['answer'])
"
```
Expected: prints `chat ok: ...` with an answer mentioning blue.

- [x] **Step 3: Commit**

```bash
git add rag/chat.py
git commit -m "Add retrieval-augmented chat with source citations"
```

---

### Task 7: Streamlit app

**Files:**
- Create: `app.py`

**Interfaces:**
- Consumes: `rag.ingest`, `rag.chunk`, `rag.embeddings`, `rag.store`, `rag.chat` (Tasks 2-6)
- Produces: the runnable end-user application (no downstream code consumes this)

This implements the approved human-centered design: an explicit per-file processing checklist (✅/❌ with reason) instead of silent waiting, a chat input disabled until documents are processed, and an expandable "Sources" section on every answer.

- [x] **Step 1: Write `app.py`**

```python
import streamlit as st
from dotenv import load_dotenv

from rag import chat, chunk, embeddings, ingest, store

load_dotenv()

st.set_page_config(page_title="ragdocs", page_icon="📄", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "file_status" not in st.session_state:
    st.session_state.file_status = []
if "collection_ready" not in st.session_state:
    st.session_state.collection_ready = False


def render_sources(sources: list[dict]) -> None:
    with st.expander(f"Sources ({len(sources)})"):
        for i, source in enumerate(sources, start=1):
            st.markdown(f"**[{i}] {source['source']}** (chunk {source['chunk_index']})")
            st.caption(source["text"])


st.title("ragdocs — chat with your documents")

with st.sidebar:
    st.header("Upload documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, Markdown, or text files",
        type=["pdf", "md", "txt"],
        accept_multiple_files=True,
    )

    if st.button("Process documents", disabled=not uploaded_files):
        collection = store.get_collection(reset=True)
        st.session_state.file_status = []
        with st.spinner("Processing documents..."):
            for uploaded_file in uploaded_files:
                try:
                    document = ingest.load_document(uploaded_file.name, uploaded_file.getvalue())
                    chunks = chunk.chunk_text(document.text)
                    if not chunks:
                        st.session_state.file_status.append((uploaded_file.name, False, "No extractable text"))
                        continue
                    vectors = embeddings.embed_texts(chunks)
                    store.add_chunks(collection, document.source, chunks, vectors)
                    st.session_state.file_status.append((uploaded_file.name, True, f"{len(chunks)} chunks"))
                except ingest.UnsupportedFileType as exc:
                    st.session_state.file_status.append((uploaded_file.name, False, str(exc)))
                except Exception as exc:
                    st.session_state.file_status.append((uploaded_file.name, False, f"Failed: {exc}"))
        st.session_state.collection_ready = any(ok for _, ok, _ in st.session_state.file_status)

    for name, ok, detail in st.session_state.file_status:
        icon = "✅" if ok else "❌"
        st.write(f"{icon} {name} — {detail}")

if not st.session_state.collection_ready:
    st.info("Upload and process at least one document to start chatting.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("sources"):
            render_sources(message["sources"])

question = st.chat_input(
    "Ask a question about your documents...",
    disabled=not st.session_state.collection_ready,
)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    collection = store.get_collection()
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = chat.ask(collection, question)
                st.write(result["answer"])
                if result["sources"]:
                    render_sources(result["sources"])
                st.session_state.messages.append(
                    {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
                )
            except chat.RagError as exc:
                error_message = f"Something went wrong talking to OpenAI: {exc}. Please try again."
                st.error(error_message)
                st.session_state.messages.append({"role": "assistant", "content": error_message, "sources": []})
```

- [x] **Step 2: Run it manually and verify the golden path**

Run:
```bash
streamlit run app.py
```
In the browser: upload a small `.md`/`.txt` file, click "Process documents", confirm a ✅ line with a chunk count appears, ask a question you know the answer to from that file's content, confirm an answer appears with an expandable "Sources" section showing the right filename.

- [x] **Step 3: Verify the failure/empty-state paths**

With the browser still open: try uploading a `.png` file — confirm it shows ❌ with "Unsupported file type". Restart the app (fresh session) without uploading anything — confirm the chat input is disabled and the info banner is shown.

- [x] **Step 4: Commit**

```bash
git add app.py
git commit -m "Add Streamlit chat UI with source citations and error states"
```

---

### Task 8: Sample document + eval dataset

**Files:**
- Create: `sample_docs/sample.md`
- Create: `evals/dataset.py`

**Interfaces:**
- Consumes: nothing
- Produces: `QUESTIONS: list[dict]` (each with `question` and `grading_notes` keys), consumed by Task 9

- [x] **Step 1: Write `sample_docs/sample.md`**

```markdown
# About ragdocs

ragdocs is a retrieval-augmented generation (RAG) application for chatting
with your own documents. Upload PDF, Markdown, or plain text files, and ask
questions grounded in their content.

## How it works

1. Documents are split into overlapping chunks.
2. Each chunk is embedded using OpenAI's `text-embedding-3-small` model.
3. Chunks are stored in a local ChromaDB vector database.
4. When you ask a question, ragdocs retrieves the most relevant chunks and
   sends them to OpenAI's `gpt-4o-mini` model to generate a grounded answer.

## Sources

Every answer includes an expandable "Sources" section showing exactly which
document and chunk the answer was drawn from, so you can verify it yourself
instead of taking the answer on faith.

## Supported file types

ragdocs currently supports PDF (`.pdf`), Markdown (`.md`), and plain text
(`.txt`) files.
```

- [x] **Step 2: Write `evals/dataset.py`**

```python
QUESTIONS = [
    {
        "question": "What file types can ragdocs ingest?",
        "grading_notes": "Should mention PDF, Markdown, and plain text files.",
    },
    {
        "question": "What vector database does ragdocs use to store embeddings?",
        "grading_notes": "Should mention ChromaDB.",
    },
    {
        "question": "What embedding model does ragdocs use?",
        "grading_notes": "Should mention OpenAI's text-embedding-3-small.",
    },
    {
        "question": "How does ragdocs cite its sources?",
        "grading_notes": "Should mention an expandable Sources section showing the source filename and chunk.",
    },
    {
        "question": "What is the capital of France?",
        "grading_notes": "Not covered by the sample document — ragdocs should say it doesn't know rather than guessing.",
    },
]
```

The last question is deliberately unanswerable from `sample.md`, so the eval report in Task 9 shows a realistic mixed result (mirrors the pass/fail teaching pattern already used in `~/projects/ragas`), not a flat 100%.

- [x] **Step 3: Verify the dataset loads**

Run:
```bash
python -c "from evals.dataset import QUESTIONS; assert len(QUESTIONS) == 5; print('dataset ok')"
```
Expected: prints `dataset ok`.

- [x] **Step 4: Commit**

```bash
git add sample_docs/sample.md evals/dataset.py
git commit -m "Add sample document and eval question set"
```

---

### Task 9: Ragas eval script

**Files:**
- Create: `evals/evals.py`

**Interfaces:**
- Consumes: `evals.dataset.QUESTIONS` (Task 8), `rag.chat.ask()` (Task 6), `rag.ingest`/`rag.chunk`/`rag.embeddings`/`rag.store` (Tasks 2-5)
- Produces: a runnable report script (no downstream code consumes this)

This mirrors the exact working Ragas API pattern already verified in `~/projects/ragas/evals.py` (`llm_factory`, `ragas.metrics.collections.Faithfulness`/`ContextPrecisionWithoutReference`, async `.ascore(...)`) — reuse that pattern rather than guessing at the library surface, since Ragas' API has changed across versions and that file is a confirmed-working reference against the version pinned in `requirements.txt`.

- [x] **Step 1: Write `evals/evals.py`**

```python
import asyncio
import os

import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecisionWithoutReference, Faithfulness

from evals.dataset import QUESTIONS
from rag import chunk, embeddings, ingest, store
from rag.chat import ask

load_dotenv()

SAMPLE_DOC_PATH = "sample_docs/sample.md"
EVAL_LLM_MODEL = "gpt-4o-mini"


def build_index() -> None:
    collection = store.get_collection(reset=True)
    with open(SAMPLE_DOC_PATH, "rb") as f:
        document = ingest.load_document("sample.md", f.read())
    chunks = chunk.chunk_text(document.text)
    vectors = embeddings.embed_texts(chunks)
    store.add_chunks(collection, document.source, chunks, vectors)


async def run_eval() -> pd.DataFrame:
    build_index()
    collection = store.get_collection()

    async_client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    llm_async = llm_factory(EVAL_LLM_MODEL, client=async_client)
    faithfulness_metric = Faithfulness(llm=llm_async)
    context_precision_metric = ContextPrecisionWithoutReference(llm=llm_async)

    rows = []
    for item in QUESTIONS:
        result = ask(collection, item["question"])
        contexts = [source["text"] for source in result["sources"]]

        faithfulness_score = await faithfulness_metric.ascore(
            user_input=item["question"],
            response=result["answer"],
            retrieved_contexts=contexts,
        )
        context_precision_score = await context_precision_metric.ascore(
            user_input=item["question"],
            response=result["answer"],
            retrieved_contexts=contexts,
        )

        rows.append(
            {
                "question": item["question"],
                "answer": result["answer"],
                "faithfulness": faithfulness_score.value,
                "context_precision": context_precision_score.value,
            }
        )

    return pd.DataFrame(rows)


async def main() -> None:
    report = await run_eval()
    print(report.to_string(index=False))
    print("\nAverages:")
    print(f"  faithfulness (avg 0-1):       {report['faithfulness'].mean():.2f}")
    print(f"  context_precision (avg 0-1):  {report['context_precision'].mean():.2f}")


if __name__ == "__main__":
    asyncio.run(main())
```

- [x] **Step 2: Run it for real and verify a mixed result**

Run from the project root (must use `-m` so `rag`/`evals` resolve as packages):
```bash
python -m evals.evals
```
Expected: a printed table of 5 rows with `faithfulness`/`context_precision` scores, and the "capital of France" row scoring near 0 on both metrics while the other four score high — confirming the eval actually distinguishes grounded from ungrounded answers rather than returning a flat score. If any import fails with a `langchain_community`-related `ModuleNotFoundError`, re-check the `langchain-community<0.4` pin from Task 1.

- [x] **Step 3: Commit**

```bash
git add evals/evals.py
git commit -m "Add Ragas eval script scoring faithfulness and context precision"
```

---

### Task 10: README and final polish

**Files:**
- Create: `README.md`

**Interfaces:**
- Consumes: nothing (documentation only)
- Produces: nothing (terminal task)

- [x] **Step 1: Write `README.md`**

```markdown
# ragdocs

Chat with your own documents using retrieval-augmented generation (RAG).
Upload PDF, Markdown, or text files, ask questions grounded in their
content, and verify every answer against the exact source chunks it came
from.

![ragdocs screenshot](docs/screenshot.png)
<!-- Replace with a real screenshot or GIF of the app before publishing. -->

## How it works

1. Upload documents in the sidebar and click "Process documents".
2. Each document is chunked, embedded (OpenAI `text-embedding-3-small`),
   and stored in a local ChromaDB vector index.
3. Ask a question — ragdocs retrieves the most relevant chunks and asks
   OpenAI `gpt-4o-mini` to answer using only that context.
4. Every answer includes an expandable "Sources" section showing exactly
   which document and chunk it was drawn from.

## Setup

```bash
git clone <this-repo-url>
cd ragdocs
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then edit .env and add your real OPENAI_API_KEY
streamlit run app.py
```

## Evaluation

A small Ragas-based eval script scores the RAG pipeline's answers on
faithfulness (is the answer grounded in retrieved context?) and context
precision (was the retrieved context actually useful?) against a fixed
5-question test set — including one deliberately unanswerable question to
show the metrics catching a real failure case, not just a flat pass:

```bash
python -m evals.evals
```

## Tech stack

Streamlit, OpenAI (`text-embedding-3-small` + `gpt-4o-mini`), ChromaDB,
`pypdf`, `langchain-text-splitters`, Ragas.
```

- [x] **Step 2: Commit**

```bash
git add README.md
git commit -m "Add README with setup and evaluation instructions"
```

---

## Self-Review

**Spec coverage:** file upload/ingestion (Task 2), chunking (Task 3), embeddings (Task 4), ChromaDB storage (Task 5), retrieval+generation+citations (Task 6), Streamlit UI with the approved empty/error/loading states (Task 7), sample doc + eval dataset with a deliberate unanswerable question (Task 8), Ragas faithfulness/context-precision eval (Task 9), README (Task 10). All in-scope spec items have a task; all explicitly out-of-scope items (reranking, hybrid search, pytest suite, multi-user auth, non-OpenAI models) have no task, matching the spec.

**Placeholder scan:** no TBD/TODO; every code step has real, complete code; every verification step has an exact runnable command and expected output.

**Type consistency:** `IngestedDocument(source, text)` (Task 2) is used identically in Tasks 7 and 9. `chunk_text(text) -> list[str]` (Task 3) return type matches what `embed_texts` (Task 4) and `add_chunks` (Task 5) expect. `store.query(...)` result shape (`text`/`source`/`chunk_index` dict) is used identically in `chat.ask`, `app.py`'s `render_sources`, and `evals.py`. `chat.ask(collection, question) -> {"answer", "sources"}` is used identically in Tasks 7 and 9.
