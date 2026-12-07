"""LLM factory for the Google Gemini chat model."""
from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


def get_llm() -> ChatGoogleGenerativeAI:
    """Return a configured ChatGoogleGenerativeAI instance."""
    load_dotenv()
    provider = (os.getenv("LLM_PROVIDER") or "google").strip().lower()
    if provider != "google":
        raise ValueError(
            f"Unsupported LLM_PROVIDER: {provider}. Only 'google' is currently supported."
        )
    model = (os.getenv("LLM_MODEL") or "gemini-3.6-flash").strip()
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key or not api_key.strip():
        raise ValueError("Missing GOOGLE_API_KEY environment variable.")
    return ChatGoogleGenerativeAI(model=model, timeout=60, max_retries=2)
