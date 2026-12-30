from langchain_chroma import Chroma


def create_vectorstore(chunks,embeddings):
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="worldcup",
        persist_directory="./chroma_db",
        collection_metadata={"hnsw:space":"cosine"}
    )
    
    
def load_vectorstore(embeddings):
    return Chroma(collection_name="worldcup",persist_directory="./chroma.db",
                  embedding_function=embeddings)