from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from transformers import PreTrainedTokenizerBase



def chunk_documents(
    docs: list[Document],
    tokenizer: PreTrainedTokenizerBase,
    chunk_size: int = 256,
    chunk_overlap: int = 40
) -> list[Document]:

    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer=tokenizer,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )

    return splitter.split_documents(docs)