"""Similarity retrieval with a configurable relevance threshold."""

from langchain_core.documents import Document


def retrieve_relevant_documents(
    vector_store,
    question: str,
    *,
    top_k: int = 5,
    relevance_threshold: float = 0.3,
) -> list[Document]:
    """Return top-k documents whose normalized relevance clears a threshold."""
    if not 0.0 <= relevance_threshold <= 1.0:
        raise ValueError("relevance_threshold must be between 0 and 1")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    scored_documents = vector_store.similarity_search_with_relevance_scores(
        question, k=top_k
    )
    return [document for document, relevance in scored_documents
            if relevance >= relevance_threshold]
