import re
from langchain_core.documents import Document


def clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"\A[ \t]*\d+[ \t]*\n", "", text)
    text = re.sub(r"\n(?![ \t]*(?:ARTICLE\b|\d+\.\d+\b|[a-z]\)|•|\n))", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def clean_documents(docs : list[Document]) -> list[Document]:
    cleaned_docs = []

    for doc in docs:
        cleaned_doc = Document(page_content=clean_text(doc.page_content), metadata=doc.metadata.copy())
        cleaned_docs.append(cleaned_doc)

    return cleaned_docs