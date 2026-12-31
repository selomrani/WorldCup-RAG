"""Build the persistent vector index from the allowed PDF pages."""

from pathlib import Path

from src.embeddings.embedding_model import create_embeddings
from src.ingestion.chunking import split_documents
from src.ingestion.document_loader import load_regulations
from src.ingestion.preprocessing import preprocess_documents
from src.retrieval.vector_store import create_vector_store


def index_regulations(pdf_path: str | Path | None = None) -> dict[str, int]:
    """Load, clean, chunk, embed, and persist the source document once."""
    documents = load_regulations(pdf_path)
    cleaned_documents = preprocess_documents(documents)
    chunks = split_documents(cleaned_documents)
    if not chunks:
        raise ValueError("The source PDF did not produce any indexable text chunks.")
    create_vector_store(chunks, create_embeddings())
    return {"pages": len(documents), "chunks": len(chunks)}
