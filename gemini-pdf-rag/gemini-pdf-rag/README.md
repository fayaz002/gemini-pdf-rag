# Gemini PDF RAG

Ask questions about your PDF files and get answers with page citations.

| Part | Tool |
| --- | --- |
| Language | Python |
| Vector database | ChromaDB |
| RAG orchestration | LangChain |
| LLM and embeddings | Google Gemini |
| Web interface | Streamlit |
| PDF text extraction | PyPDF |

## How it works

```
PDF -> PyPDF -> chunks -> Gemini embeddings -> ChromaDB
question -> embedding -> top 4 chunks -> Gemini -> answer with citations
```

Follow-up questions are first rewritten into standalone questions, so "what about
the second one?" still retrieves the right passages.

## Setup

Needs Python 3.10 or newer and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/fayaz002/gemini-pdf-rag.git
cd gemini-pdf-rag
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then put your key in .env
streamlit run app.py
```

Upload PDFs in the sidebar, click **Index files**, then ask a question.

## Configuration

| Variable | Default |
| --- | --- |
| `GOOGLE_API_KEY` | none (can also be typed in the sidebar) |
| `GEMINI_CHAT_MODEL` | `gemini-3.8-flash` |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-2` |
| `CHROMA_DIR` | `chroma_db` |

## Project layout

```
app.py              Streamlit interface
rag/config.py       settings
rag/ingest.py       PDF extraction and chunking
rag/embeddings.py   Gemini embeddings
rag/store.py        ChromaDB storage
rag/chain.py        LangChain retrieval and answering
tests/              offline tests
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use stand-in models and do not call the Gemini API.

## Limitations

- Scanned (image-only) PDFs need OCR first.
- The index is shared by everyone using the same running app. Run it for yourself,
  or add per-user collections before hosting it for others.
- Text from your PDFs and your questions are sent to the Gemini API.
