"""Sentence Transformers embeddings for the English regulations corpus."""

from langchain_huggingface import HuggingFaceEmbeddings

from src.config.settings import get_settings


def create_embeddings() -> HuggingFaceEmbeddings:
    """Create the configured normalized Sentence Transformers embeddings."""
    settings = get_settings()
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": settings.embedding_device},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 16},
    )


