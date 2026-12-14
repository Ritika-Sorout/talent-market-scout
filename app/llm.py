from langchain_google_genai import ChatGoogleGenerativeAI
from app.config import GEMINI_FALLBACK_MODEL, GEMINI_MODEL


def get_llm(role: str = "default") -> ChatGoogleGenerativeAI:
    """Return primary or fallback Gemini chat model. Tests inject a stub factory instead."""
    model = GEMINI_FALLBACK_MODEL if role.endswith("_fallback") else GEMINI_MODEL
    return ChatGoogleGenerativeAI(model=model)
