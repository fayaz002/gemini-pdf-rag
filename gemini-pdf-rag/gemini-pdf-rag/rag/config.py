"""Settings, read from environment variables (or a local .env file)."""
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    chat_model: str = field(default_factory=lambda: os.getenv("GEMINI_CHAT_MODEL", "gemini-3.8-flash"))
    embedding_model: str = field(default_factory=lambda: os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2"))
    chroma_dir: str = field(default_factory=lambda: os.getenv("CHROMA_DIR", "chroma_db"))
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 4
