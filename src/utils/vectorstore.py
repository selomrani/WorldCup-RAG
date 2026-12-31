"""Compatibility names for vector store helpers used in the notebook."""

from src.retrieval.vector_store import create_vector_store, load_vector_store


def create_vectorstore(chunks, embeddings):
    """Backward-compatible alias for create_vector_store."""
    return create_vector_store(chunks, embeddings)


def load_vectorstore(embeddings):
    """Backward-compatible alias for load_vector_store."""
    return load_vector_store(embeddings)
