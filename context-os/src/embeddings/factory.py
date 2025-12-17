"""
Embedder factory for Context OS.

Creates the appropriate embedder based on configuration.
"""

from enum import Enum
from typing import Optional
from pathlib import Path

from .base import BaseEmbedder

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))


class EmbedderType(str, Enum):
    """Available embedder types."""
    GEMINI = "gemini"
    NOMIC = "nomic"
    NOMIC_CODE = "nomic_code"
    # Future: VOYAGE = "voyage", OPENAI = "openai"


def create_embedder(
    embedder_type: Optional[EmbedderType] = None,
    **kwargs
) -> BaseEmbedder:
    """
    Factory function to create the appropriate embedder.
    
    Args:
        embedder_type: Type of embedder to create. If None, reads from config.
        **kwargs: Additional arguments passed to the embedder constructor.
        
    Returns:
        BaseEmbedder instance
        
    Raises:
        ValueError: If embedder type is unknown
        ImportError: If required dependencies are not installed
    """
    from config import get_settings
    
    settings = get_settings()
    
    # Get embedder type from config if not specified
    if embedder_type is None:
        embedder_type_str = getattr(settings, 'embedder_type', 'nomic')
        embedder_type = EmbedderType(embedder_type_str)
    
    if embedder_type == EmbedderType.GEMINI:
        from .gemini_embedder import GeminiEmbedder
        return GeminiEmbedder(
            api_key=kwargs.get('api_key', settings.gemini_api_key),
            model=kwargs.get('model', settings.embedding_model)
        )
    
    elif embedder_type in (EmbedderType.NOMIC, EmbedderType.NOMIC_CODE):
        from .nomic_embedder import NomicCodeEmbedder
        
        # Default model
        model_name = kwargs.get('model', getattr(settings, 'nomic_model', 'nomic-ai/nomic-embed-text-v1.5'))
        device = kwargs.get('device', getattr(settings, 'embedder_device', 'auto'))
        
        return NomicCodeEmbedder(
            model_name=model_name,
            device=device,
            trust_remote_code=True,
            cache_dir=kwargs.get('cache_dir')
        )
    
    else:
        raise ValueError(f"Unknown embedder type: {embedder_type}")


def get_default_embedder() -> BaseEmbedder:
    """
    Get the default embedder based on configuration.
    
    Returns:
        BaseEmbedder instance configured from settings
    """
    return create_embedder()
