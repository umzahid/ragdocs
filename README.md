# ragdocs

**Chat with your own documents using retrieval-augmented generation (RAG).**
Upload PDF, Markdown, or text files, ask questions grounded in their content,
and verify every answer against the exact source chunks it came from —
built to demonstrate a RAG pipeline from first principles (chunking,
embeddings, vector search, prompt construction, and evaluation), not just
wrap a framework.

![ragdocs screenshot](docs/screenshot.png)

## Features

- 📄 Upload multiple PDF, Markdown, or `.txt` files at once
- 🔍 Every answer is grounded only in your uploaded documents — no outside
  knowledge, and it says "I don't know" when the answer isn't in your docs
- 📌 Expandable **Sources** section on every answer showing the exact
  document, chunk, and text used to generate it
- ✅ Clear per-file processing status (chunk count on success, reason on
  failure) instead of a silent upload
- 📊 A Ragas-based eval script scoring faithfulness and context precision
  against a fixed test set, including a deliberately unanswerable question

## How it works

```
Upload (PDF/MD/TXT)
   │
   ▼
Chunk (800 chars, 100 overlap)
   │
   ▼
Embed (OpenAI text-embedding-3-small)
   │
   ▼
Store (ChromaDB, persisted locally)
   │
   ▼
Ask a question ──► Embed query ──► Retrieve top-4 chunks ──► gpt-4o-mini ──► Grounded answer + cited sources
```

## Tools & tech stack

| Tool | Purpose |
|---|---|
| [Python 3.11](https://www.python.org/) | Runtime (pinned — ChromaDB's native deps lag behind the newest CPython) |
| [Streamlit](https://streamlit.io/) | Web UI — file upload, chat interface, session state |
| [OpenAI API](https://platform.openai.com/) | `text-embedding-3-small` for embeddings, `gpt-4o-mini` for generation |
| [ChromaDB](https://www.trychroma.com/) | Local persistent vector database |
| [pypdf](https://pypdf.readthedocs.io/) | PDF text extraction |
| [langchain-text-splitters](https://python.langchain.com/docs/modules/data_connection/document_transformers/) | Recursive character-based chunking with overlap |
| [Ragas](https://docs.ragas.io/) | RAG evaluation — faithfulness and context precision metrics |
| [python-dotenv](https://pypi.org/project/python-dotenv/) | Loads `OPENAI_API_KEY` from `.env` |
| [pandas](https://pandas.pydata.org/) | Formats the eval report |

## Project structure

```
ragdocs/
  app.py                 # Streamlit entrypoint (UI)
  rag/
    ingest.py             # PDF/Markdown/text loading
    chunk.py               # Text chunking
    embeddings.py            # OpenAI embeddings wrapper
    store.py                  # ChromaDB persistent vector store
    chat.py                    # Retrieval + grounded generation
  evals/
    dataset.py             # Fixed eval question set
    evals.py                 # Ragas faithfulness/context-precision scoring
  sample_docs/sample.md    # Sample document for demo + eval
  requirements.txt
  env.example
```

## Running it locally

Requires Python 3.11 and an [OpenAI API key](https://platform.openai.com/api-keys).

```bash
# 1. Clone the repo
git clone <this-repo-url>
cd ragdocs

# 2. Create and activate a Python 3.11 virtual environment
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up your environment file
cp env.example .env
# then edit .env and replace the placeholder with your real OPENAI_API_KEY

# 5. Run the app
streamlit run app.py
```

Streamlit will open the app at **http://localhost:8501**. Upload
`sample_docs/sample.md` (included in the repo) or your own PDF/Markdown/text
file, click **Process documents**, and start asking questions.

## Running the evaluation

Scores the RAG pipeline on faithfulness (is the answer grounded in the
retrieved context?) and context precision (was the retrieved context
actually useful?) against a fixed 5-question test set — including one
question the sample document can't answer, so the eval demonstrates the
metrics catching a real failure case rather than a flat pass:

```bash
python -m evals.evals
```

## Tech notes

- `ragas[all]>=0.3.0` requires `langchain-community<0.4` pinned in
  `requirements.txt` — a newer `langchain-community` removes a module
  `ragas` imports unconditionally, breaking `import ragas` otherwise.
- The local vector index (`chroma_db/`) is rebuilt from scratch every time
  you click **Process documents** — it's a single-user demo tool, so
  re-processing replaces the index rather than accumulating duplicates.
