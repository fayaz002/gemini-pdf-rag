"""Gemini embeddings for retrieval.

gemini-embedding-2 takes the task (document vs. query) as a text prefix
instead of the `task_type` parameter, so we add the prefixes here.
"""
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

DOCUMENT_PREFIX = "title: none | text: "
QUERY_PREFIX = "task: question answering | query: "


class PrefixedEmbeddings(Embeddings):
    def __init__(self, base: Embeddings):
        self.base = base

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.base.embed_documents([DOCUMENT_PREFIX + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self.base.embed_query(QUERY_PREFIX + text)


def gemini_embeddings(model: str, api_key: str) -> Embeddings:
    base = GoogleGenerativeAIEmbeddings(model=model, api_key=api_key)
    # The prefixes are specific to gemini-embedding-2.
    return PrefixedEmbeddings(base) if "embedding-2" in model else base
