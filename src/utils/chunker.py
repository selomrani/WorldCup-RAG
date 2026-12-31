from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.config.settings import get_settings



def chunk_documents(
    docs: list[Document],
    tokenizer: PreTrainedTokenizerBase | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:

    settings = get_settings()
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(settings.embedding_model)
    if chunk_size is None:
        chunk_size = settings.chunk_size
    if chunk_overlap is None:
        chunk_overlap = settings.chunk_overlap

    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer=tokenizer,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )

    return splitter.split_documents(docs)
