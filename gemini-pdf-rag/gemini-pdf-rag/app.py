"""Streamlit interface. Run with: streamlit run app.py"""
import os

import streamlit as st

from rag.chain import gemini_llm, retrieve, stream_answer
from rag.config import Settings
from rag.embeddings import gemini_embeddings
from rag.ingest import PDFError, chunk_pdf
from rag.store import add_chunks, clear, indexed_files, open_store

st.set_page_config(page_title="Chat with your PDFs", page_icon="📄")
settings = Settings()


@st.cache_resource(show_spinner=False)
def load_backend(api_key: str):
    embeddings = gemini_embeddings(settings.embedding_model, api_key)
    store = open_store(embeddings, settings.chroma_dir, settings.embedding_model)
    return gemini_llm(settings.chat_model, api_key), store


def show_sources(sources: list[dict]) -> None:
    with st.expander("Sources"):
        for i, source in enumerate(sources, start=1):
            st.markdown(f"**[{i}]** {source['source']}, page {source['page']}")
            st.text(source["text"])


st.title("📄 Chat with your PDFs")
st.session_state.setdefault("messages", [])

with st.sidebar:
    api_key = os.getenv("GOOGLE_API_KEY") or st.text_input(
        "Google API key", type="password", help="Create one at https://aistudio.google.com/apikey"
    )

if not api_key:
    st.info("Add your Google API key in the sidebar, or set GOOGLE_API_KEY in .env.")
    st.stop()

llm, store = load_backend(api_key)

with st.sidebar:
    uploads = st.file_uploader("PDF files", type="pdf", accept_multiple_files=True)
    if st.button("Index files", disabled=not uploads):
        for upload in uploads:
            try:
                with st.spinner(f"Indexing {upload.name}..."):
                    chunks = chunk_pdf(upload.getvalue(), upload.name,
                                       settings.chunk_size, settings.chunk_overlap)
                    added = add_chunks(store, chunks)
                if added:
                    st.success(f"{upload.name}: {added} chunks indexed")
                else:
                    st.info(f"{upload.name} is already indexed")
            except PDFError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Could not index {upload.name}: {exc}")

    files = indexed_files(store)
    if files:
        st.subheader("Indexed")
        for name in files:
            st.text(name)
        if st.button("Clear index"):
            clear(store)
            st.session_state.messages = []
            st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

question = st.chat_input("Ask a question about your documents", disabled=not files)
if not files:
    st.info("Upload a PDF and click **Index files** to start.")

if question:
    history = [("human" if m["role"] == "user" else "ai", m["content"])
               for m in st.session_state.messages][-6:]
    with st.chat_message("user"):
        st.markdown(question)
    try:
        with st.chat_message("assistant"):
            with st.spinner("Searching..."):
                docs = retrieve(llm, store, question, history, settings.top_k)
            answer = st.write_stream(stream_answer(llm, question, docs, history))
            sources = [{**d.metadata, "text": d.page_content} for d in docs]
            show_sources(sources)
    except Exception as exc:
        st.error(f"Gemini request failed: {exc}")
    else:
        st.session_state.messages += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer, "sources": sources},
        ]
