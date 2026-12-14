from langchain_google_genai import ChatGoogleGenerativeAI
from app.config import GEMINI_MODEL


def get_llm(role: str = "default") -> ChatGoogleGenerativeAI:
    """Return a configured chat model. Tests inject a stub factory instead."""
    return ChatGoogleGenerativeAI(model=GEMINI_MODEL)
