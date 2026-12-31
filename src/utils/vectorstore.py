from pathlib import Path

from langchain_chroma import Chroma


PERSIST_DIRECTORY = Path(__file__).resolve().parents[2] / "storage" / "chroma_db"
COLLECTION_NAME = "worldcup"


def create_vectorstore(chunks, embeddings):
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(PERSIST_DIRECTORY),
        collection_metadata={"hnsw:space": "cosine"},
    )


def load_vectorstore(embeddings):
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(PERSIST_DIRECTORY),
        embedding_function=embeddings,
    )
