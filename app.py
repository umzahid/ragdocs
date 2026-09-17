import random

import streamlit as st
from dotenv import load_dotenv

from rag import chat, chunk, embeddings, ingest, store

load_dotenv()

st.set_page_config(page_title="ragdocs", page_icon="📄", layout="wide")

PROCESSING_TIPS = [
    "Chunking your document into bite-sized pieces of wisdom...",
    "Politely asking the vector database to remember this...",
    "Converting your words into a very long list of numbers...",
    "Teaching the embeddings model your document's vibe...",
    "Filing chunks away for later retrieval...",
    "Measuring your document in 800-character increments...",
]

THINKING_TIPS = [
    "Consulting the embeddings oracle...",
    "Retrieving the 4 most relevant thoughts...",
    "Convincing the LLM not to make things up...",
    "Double-checking sources so we don't hallucinate...",
    "Grounding the answer in reality, no vibes-based answers here...",
    "Politely interrogating gpt-4o-mini...",
]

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
        with st.spinner(random.choice(PROCESSING_TIPS)):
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
        with st.spinner(random.choice(THINKING_TIPS)):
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
