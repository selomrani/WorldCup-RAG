"""Split cleaned pages into tokenizer-sized retrieval chunks."""

from langchain_core.documents import Document
from transformers import AutoTokenizer

from src.config.settings import get_settings
from src.utils.chunker import chunk_documents


def split_documents(documents: list[Document]) -> list[Document]:
    """Chunk pages with the configured model tokenizer and settings."""
    settings = get_settings()
    tokenizer = AutoTokenizer.from_pretrained(settings.embedding_model)
    return chunk_documents(
        documents,
        tokenizer=tokenizer,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
