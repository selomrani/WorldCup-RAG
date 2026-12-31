"""OpenAI chat model configuration."""

from langchain_openai import ChatOpenAI

from src.config.settings import get_settings


def create_llm() -> ChatOpenAI:
    """Create the configured chat model, requiring a key only when used."""
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to the project .env file.")
    return ChatOpenAI(
        model=settings.openai_model,
        temperature=settings.temperature,
        api_key=settings.openai_api_key,
    )
