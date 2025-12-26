"""
LLM module for Context OS.

Provides pluggable LLM backends:
- Foundry (local, OpenAI-compatible)
- Ollama (local, OpenAI-compatible)
- Gemini (API)
"""

from .base import BaseLLM, LLMConfig
from .foundry import FoundryLLM
from .factory import create_llm, LLMProvider, get_default_llm

__all__ = [
    "BaseLLM",
    "LLMConfig", 
    "FoundryLLM",
    "create_llm",
    "LLMProvider",
    "get_default_llm",
]
