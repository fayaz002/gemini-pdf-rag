"""Extract text from a PDF with PyPDF and split it into chunks."""
import hashlib
import io

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PyPdfError


class PDFError(ValueError):
    """The PDF could not be read or has no extractable text."""


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_pages(data: bytes, name: str) -> list[Document]:
    """Return one Document per page that has text."""
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise PDFError(f"{name} is password-protected.")
        pages = [(number, (page.extract_text() or "").strip())
                 for number, page in enumerate(reader.pages, start=1)]
    except PyPdfError as exc:
        raise PDFError(f"{name} could not be read: {exc}") from exc

    docs = [Document(page_content=text, metadata={"source": name, "page": number})
            for number, text in pages if text]
    if not docs:
        raise PDFError(f"{name} has no extractable text. Scanned PDFs need OCR first.")
    return docs


def chunk_pdf(data: bytes, name: str, chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(extract_pages(data, name))
    digest = file_hash(data)
    for chunk in chunks:
        chunk.metadata["file_hash"] = digest
    return chunks
