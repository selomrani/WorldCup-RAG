"""Persistent Chroma collection configuration and lifecycle helpers."""

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.config.settings import get_settings


def create_vector_store(chunks: list[Document], embeddings: Embeddings) -> Chroma:
    """Create a persistent cosine-similarity collection from document chunks."""
    settings = get_settings()
    settings.chroma_path.mkdir(parents=True, exist_ok=True)
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=settings.collection_name,
        persist_directory=str(settings.chroma_path),
        collection_metadata={"hnsw:space": "cosine"},
    )


def load_vector_store(embeddings: Embeddings) -> Chroma:
    """Open the existing persistent collection without reindexing it."""
    settings = get_settings()
    return Chroma(
        collection_name=settings.collection_name,
        persist_directory=str(settings.chroma_path),
        embedding_function=embeddings,
    )
