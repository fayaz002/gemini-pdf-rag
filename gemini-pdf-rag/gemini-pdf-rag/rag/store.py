"""The ChromaDB vector store."""
import re

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

BATCH_SIZE = 50


def open_store(embeddings: Embeddings, persist_dir: str, embedding_model: str) -> Chroma:
    # One collection per embedding model: vectors from different models don't mix.
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", embedding_model).strip("-")
    return Chroma(
        collection_name=f"pdfs-{slug}",
        embedding_function=embeddings,
        persist_directory=persist_dir,
        collection_metadata={"hnsw:space": "cosine"},
    )


def add_chunks(store: Chroma, chunks: list[Document]) -> int:
    """Index one file's chunks. Returns 0 if that file is already indexed.

    If embedding fails part-way, the file is removed again so a retry starts clean.
    """
    if not chunks:
        return 0
    digest = chunks[0].metadata["file_hash"]
    if store.get(where={"file_hash": digest}, limit=1)["ids"]:
        return 0
    ids = [f"{digest}-{i}" for i in range(len(chunks))]
    try:
        for start in range(0, len(chunks), BATCH_SIZE):
            end = start + BATCH_SIZE
            store.add_documents(chunks[start:end], ids=ids[start:end])
    except Exception:
        store.delete(ids=ids)
        raise
    return len(chunks)


def indexed_files(store: Chroma) -> list[str]:
    metadatas = store.get(include=["metadatas"])["metadatas"]
    return sorted({m["source"] for m in metadatas})


def clear(store: Chroma) -> None:
    ids = store.get(include=[])["ids"]
    for start in range(0, len(ids), 1000):
        store.delete(ids=ids[start:start + 1000])
