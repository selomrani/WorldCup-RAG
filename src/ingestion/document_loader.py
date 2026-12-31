"""Load the allowed articles from the source PDF."""

from pathlib import Path

from langchain_core.documents import Document

from src.config.settings import get_settings
from src.utils.pdf_loader import load_pdf


def load_regulations(pdf_path: str | Path | None = None) -> list[Document]:
    """Load PDF pages 8 through 72, preserving PyPDFLoader metadata."""
    path = Path(pdf_path) if pdf_path is not None else get_settings().pdf_path
    if not path.is_file():
        raise FileNotFoundError(
            f"Source PDF not found at {path}. Put it in data/raw/ or pass --pdf."
        )
    return load_pdf(str(path))
