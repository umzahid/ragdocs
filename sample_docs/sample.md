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
