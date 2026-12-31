"""Clean document text while preserving source metadata."""

from langchain_core.documents import Document

from src.utils.cleaner import clean_documents


def preprocess_documents(documents: list[Document]) -> list[Document]:
    """Normalize whitespace and remove obvious page-number noise."""
    return clean_documents(documents)
