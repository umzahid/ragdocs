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
cp env.example .env   # then edit .env and add your real OPENAI_API_KEY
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
