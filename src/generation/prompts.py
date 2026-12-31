"""Grounded answer prompt for World Cup 2026 regulations."""

from langchain_core.prompts import ChatPromptTemplate


REFUSAL_MESSAGE = (
    "I don't have enough information in the provided regulations to answer that question."
)

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You answer questions about the FIFA World Cup 2026 regulations.
Use only the supplied context. Do not rely on outside knowledge or infer a rule
that the context does not establish. If the context does not contain enough
information to answer, reply with this exact sentence and nothing else:
{refusal_message}
When you answer, cite each factual claim with its source page in the form
[Page N]. Keep the answer concise and answer in the language of the question.""",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)
