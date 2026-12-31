"""LCEL RAG chain shared by interactive queries and evaluation."""

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough

from src.config.settings import get_settings
from src.generation.prompts import RAG_PROMPT, REFUSAL_MESSAGE
from src.retrieval.retriever import retrieve_relevant_documents


def _format_context(documents: list[Document]) -> str:
    blocks = []
    for document in documents:
        metadata = document.metadata
        page = metadata.get("page", metadata.get("page_number"))
        if isinstance(page, int):
            page += 1
        source = str(metadata.get("source", "FW26.pdf")).rsplit("/", 1)[-1]
        label = f"{source}, page {page}" if page is not None else source
        blocks.append(f"[{label}]\n{document.page_content}")
    return "\n\n".join(blocks)


def _source_references(documents: list[Document]) -> list[dict[str, str | int]]:
    sources: list[dict[str, str | int]] = []
    seen: set[tuple[str, int | None]] = set()
    for document in documents:
        source = str(document.metadata.get("source", "FW26.pdf")).rsplit("/", 1)[-1]
        page = document.metadata.get("page", document.metadata.get("page_number"))
        page_number = page + 1 if isinstance(page, int) else None
        key = (source, page_number)
        if key in seen:
            continue
        seen.add(key)
        reference: dict[str, str | int] = {"source": source}
        if page_number is not None:
            reference["page"] = page_number
        sources.append(reference)
    return sources


def _finish_answer(payload: dict) -> dict:
    answer = str(payload["answer"]).strip()
    if answer == REFUSAL_MESSAGE:
        return {"answer": REFUSAL_MESSAGE, "sources": []}
    return {"answer": answer, "sources": payload["sources"]}


def build_rag_chain(
    vector_store,
    llm,
    *,
    top_k: int | None = None,
    relevance_threshold: float | None = None,
):
    """Build an LCEL chain that gates generation on relevant retrieved context."""
    settings = get_settings()
    selected_top_k = settings.top_k if top_k is None else top_k
    selected_threshold = settings.relevance_threshold if relevance_threshold is None else relevance_threshold

    retrieve = RunnableLambda(
        lambda question: {
            "question": question,
            "documents": retrieve_relevant_documents(
                vector_store,
                question,
                top_k=selected_top_k,
                relevance_threshold=selected_threshold,
            ),
        }
    )
    generate_answer = (
        RunnablePassthrough.assign(
            context=lambda payload: _format_context(payload["documents"]),
            refusal_message=lambda _: REFUSAL_MESSAGE,
        )
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )
    answer_with_sources = (
        RunnablePassthrough.assign(
            answer=generate_answer,
            sources=lambda payload: _source_references(payload["documents"]),
        )
        | RunnableLambda(_finish_answer)
    )
    no_context = RunnableLambda(lambda _: {"answer": REFUSAL_MESSAGE, "sources": []})
    return retrieve | RunnableBranch(
        (lambda payload: not payload["documents"], no_context),
        answer_with_sources,
    )
