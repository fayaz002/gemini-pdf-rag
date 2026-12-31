"""Offline tests: fake models stand in for Gemini, so no API key is needed."""
import io

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from reportlab.pdfgen import canvas
from streamlit.testing.v1 import AppTest

from rag.chain import retrieve, stream_answer
from rag.embeddings import DOCUMENT_PREFIX, QUERY_PREFIX, PrefixedEmbeddings
from rag.ingest import PDFError, chunk_pdf
from rag.store import add_chunks, clear, indexed_files, open_store


class WordEmbeddings(Embeddings):
    words = ["cat", "rocket", "bread"]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        return [float(text.lower().count(w)) + 0.01 for w in self.words]


def make_pdf(*pages: str) -> bytes:
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    for text in pages:
        pdf.drawString(72, 720, text)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


@pytest.fixture
def store(tmp_path):
    return open_store(WordEmbeddings(), str(tmp_path), "test-model")


def test_chunks_keep_source_and_page():
    chunks = chunk_pdf(make_pdf("cat facts", "rocket facts"), "a.pdf", 1000, 150)
    assert [(c.metadata["source"], c.metadata["page"]) for c in chunks] == [("a.pdf", 1), ("a.pdf", 2)]


@pytest.mark.parametrize("data", [b"not a pdf", make_pdf("")])
def test_unreadable_or_empty_pdf_is_rejected(data):
    with pytest.raises(PDFError):
        chunk_pdf(data, "bad.pdf", 1000, 150)


def test_index_retrieve_answer_and_clear(store):
    chunks = chunk_pdf(make_pdf("The cat sleeps.", "The rocket launches."), "a.pdf", 1000, 150)
    assert add_chunks(store, chunks) == 2
    assert add_chunks(store, chunks) == 0  # same file again
    assert indexed_files(store) == ["a.pdf"]

    llm = FakeListChatModel(responses=["When does the rocket launch?", "On page 2 [1]."])
    history = [("human", "Tell me about spaceflight"), ("ai", "Sure.")]
    docs = retrieve(llm, store, "When does it launch?", history, k=1)
    assert docs[0].metadata["page"] == 2
    assert "".join(stream_answer(llm, "When does it launch?", docs, history)) == "On page 2 [1]."

    clear(store)
    assert indexed_files(store) == []


def test_failed_indexing_leaves_nothing_behind(store, monkeypatch):
    monkeypatch.setattr("rag.store.BATCH_SIZE", 1)
    chunks = chunk_pdf(make_pdf("cat", "rocket"), "a.pdf", 1000, 150)
    real_add, calls = store.add_documents, []

    def flaky_add(docs, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("rate limit")
        return real_add(docs, **kwargs)

    monkeypatch.setattr(store, "add_documents", flaky_add)
    with pytest.raises(RuntimeError):
        add_chunks(store, chunks)
    assert indexed_files(store) == []


def test_prefixes_are_added():
    seen = []

    class Spy(WordEmbeddings):
        def embed_documents(self, texts):
            seen.extend(texts)
            return [[0.0]]

        def embed_query(self, text):
            seen.append(text)
            return [0.0]

    embeddings = PrefixedEmbeddings(Spy())
    embeddings.embed_documents(["doc"])
    embeddings.embed_query("q")
    assert seen == [DOCUMENT_PREFIX + "doc", QUERY_PREFIX + "q"]


def test_app_asks_for_api_key(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not app.exception
    assert "API key" in app.info[0].value


def test_app_loads_with_a_key(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy")
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path))
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not app.exception
    assert app.chat_input[0].disabled
