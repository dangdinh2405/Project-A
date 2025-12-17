"""
Embeddings module for Context OS.

Provides pluggable embedding backends for code understanding.
"""

from .base import BaseEmbedder, EmbeddingResult
from .nomic_embedder import NomicCodeEmbedder
from .gemini_embedder import GeminiEmbedder
from .factory import create_embedder, EmbedderType

__all__ = [
    "BaseEmbedder",
    "EmbeddingResult",
    "NomicCodeEmbedder", 
    "GeminiEmbedder",
    "create_embedder",
    "EmbedderType",
]
