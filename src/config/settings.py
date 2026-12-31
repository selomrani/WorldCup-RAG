"""Centralized application settings loaded from the project .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _int_setting(name: str, default: int) -> int:
    value = os.getenv(name)
    return default if value is None else int(value)


def _float_setting(name: str, default: float) -> float:
    value = os.getenv(name)
    return default if value is None else float(value)


@dataclass(frozen=True)
class Settings:
    """Runtime configuration for ingestion, retrieval, and generation."""

    project_root: Path = PROJECT_ROOT
    pdf_path: Path = PROJECT_ROOT / "data" / "raw" / "FW26.pdf"
    chroma_path: Path = PROJECT_ROOT / "storage" / "chroma_db"
    collection_name: str = "worldcup"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_device: str = "cpu"
    chunk_size: int = 256
    chunk_overlap: int = 40
    top_k: int = 5
    relevance_threshold: float = 0.3
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    temperature: float = 0.0


def get_settings() -> Settings:
    """Read settings from environment variables, using project defaults."""
    return Settings(
        pdf_path=Path(os.getenv("PDF_PATH", str(PROJECT_ROOT / "data/raw/FW26.pdf"))),
        chroma_path=Path(os.getenv("CHROMA_PATH", str(PROJECT_ROOT / "storage/chroma_db"))),
        collection_name=os.getenv("CHROMA_COLLECTION", "worldcup"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        embedding_device=os.getenv("EMBEDDING_DEVICE", "cpu"),
        chunk_size=_int_setting("CHUNK_SIZE", 256),
        chunk_overlap=_int_setting("CHUNK_OVERLAP", 40),
        top_k=_int_setting("TOP_K", 5),
        relevance_threshold=_float_setting("RELEVANCE_THRESHOLD", 0.3),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=_float_setting("LLM_TEMPERATURE", 0.0),
    )
