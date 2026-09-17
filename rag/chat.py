import os

from openai import OpenAI

from rag import embeddings, store

CHAT_MODEL = "gpt-4o-mini"
TOP_K = 4

SYSTEM_PROMPT = (
    "You answer questions about the user's uploaded documents using only the "
    "context provided below, whether the user asks a direct question or makes "
    "a request like 'tell me about this' or 'summarize this'. "
    "If the context does not contain the information needed, say you don't know. "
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
