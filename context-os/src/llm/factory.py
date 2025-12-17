"""
LLM factory for Context OS.

Creates LLM instances based on configuration.
"""

from enum import Enum
from typing import Optional
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import get_settings
from .base import BaseLLM, LLMConfig


class LLMProvider(Enum):
    """Available LLM providers."""
    FOUNDRY = "foundry"
    OLLAMA = "ollama"
    GEMINI = "gemini"


def create_llm(
    provider: Optional[LLMProvider] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    **kwargs
) -> BaseLLM:
    """
    Create an LLM instance based on provider type.
    
    Args:
        provider: LLM provider type (default: from config or FOUNDRY)
        base_url: API base URL (for local providers)
        model: Model name
        **kwargs: Additional config options
        
    Returns:
        BaseLLM instance
        
    Example:
        # Default (Foundry)
        llm = create_llm()
        
        # Specific provider
        llm = create_llm(LLMProvider.FOUNDRY, base_url="http://localhost:54329")
    """
    settings = get_settings()
    
    # Determine provider
    if provider is None:
        provider_str = getattr(settings, 'llm_provider', 'foundry')
        try:
            provider = LLMProvider(provider_str)
        except ValueError:
            provider = LLMProvider.FOUNDRY
    
    # Create based on provider
    if provider == LLMProvider.FOUNDRY:
        from .foundry import FoundryLLM
        
        config = LLMConfig(
            base_url=base_url or getattr(settings, 'llm_base_url', 'http://127.0.0.1:49358/v1'),
            model=model or getattr(settings, 'local_llm_model', 'qwen2.5-coder-14b-instruct-trtrtx-gpu:2'),
            **kwargs
        )
        return FoundryLLM(config=config)
    
    elif provider == LLMProvider.OLLAMA:
        # Ollama uses same interface as Foundry (OpenAI-compatible)
        from .foundry import FoundryLLM
        
        config = LLMConfig(
            base_url=base_url or "http://127.0.0.1:11434",
            model=model or "qwen2.5-coder:7b",
            **kwargs
        )
        return FoundryLLM(config=config)
    
    elif provider == LLMProvider.GEMINI:
        from .gemini import GeminiLLM
        
        return GeminiLLM(
            api_key=settings.gemini_api_key,
            model=model or settings.llm_model
        )
    
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")


def get_default_llm() -> BaseLLM:
    """
    Get the default LLM based on availability.
    
    Tries in order:
    1. Foundry (if running)
    2. Ollama (if running)
    3. Gemini (if API key available)
    
    Returns:
        Available LLM instance
    """
    # Try Foundry first
    try:
        llm = create_llm(LLMProvider.FOUNDRY)
        if llm.is_available():
            return llm
    except:
        pass
    
    # Try Ollama
    try:
        llm = create_llm(LLMProvider.OLLAMA)
        if llm.is_available():
            return llm
    except:
        pass
    
    # Fallback to Gemini
    settings = get_settings()
    if settings.gemini_api_key:
        return create_llm(LLMProvider.GEMINI)
    
    raise RuntimeError("No LLM provider available. Start Foundry/Ollama or set GEMINI_API_KEY.")
