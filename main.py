"""WorldCup AI command-line interface."""

import argparse
from collections.abc import Sequence

from src.embeddings.embedding_model import create_embeddings
from src.generation.llm import create_llm
from src.ingestion.indexing import index_regulations
from src.pipelines.rag_chain import build_rag_chain
from src.retrieval.vector_store import load_vector_store


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ask questions about World Cup 2026 regulations.")
    commands = parser.add_subparsers(dest="command", required=True)

    index_parser = commands.add_parser("index", help="Build or replace the local Chroma index.")
    index_parser.add_argument("--pdf", help="Source PDF path (defaults to PDF_PATH).")

    ask_parser = commands.add_parser("ask", help="Ask a question against the existing index.")
    ask_parser.add_argument("question", help="Question in English.")
    return parser


def _index(pdf_path: str | None) -> int:
    counts = index_regulations(pdf_path)
    print(f"Indexed {counts['pages']} PDF pages into {counts['chunks']} chunks.")
    return 0


def _ask(question: str) -> int:
    embeddings = create_embeddings()
    vector_store = load_vector_store(embeddings)
    if not vector_store.get(limit=1).get("ids"):
        print("The vector index is empty. Run `uv run python main.py index` first.")
        return 2

    chain = build_rag_chain(vector_store, create_llm())
    result = chain.invoke(question)
    print(result["answer"])
    if result["sources"]:
        print("\nSources:")
        for source in result["sources"]:
            page = f", page {source['page']}" if "page" in source else ""
            print(f"- {source['source']}{page}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run an explicit index or query command."""
    args = _build_parser().parse_args(argv)
    if args.command == "index":
        return _index(args.pdf)
    return _ask(args.question)


if __name__ == "__main__":
    raise SystemExit(main())
