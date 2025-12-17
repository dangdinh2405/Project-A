"""
Gemini embedder for Context OS.

Wraps the existing Gemini embedding functionality with the BaseEmbedder interface.
"""

from typing import List, Optional
from pathlib import Path
import time

from .base import BaseEmbedder, TaskType

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import get_settings

try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


class GeminiEmbedder(BaseEmbedder):
    """
    Embedder using Google Gemini API.
    
    Uses text-embedding-004 model for code embeddings.
    Good for general purpose, requires API key.
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "models/text-embedding-004"
    ):
        """
        Initialize Gemini embedder.
        
        Args:
            api_key: Google AI API key
            model: Embedding model name
        """
        if not GENAI_AVAILABLE:
            raise ImportError(
                "google-generativeai package not installed. "
                "Install with: pip install google-generativeai"
            )
        
        self._api_key = api_key or get_settings().gemini_api_key
        self._model_name = model
        self._dimension = 768  # Gemini text-embedding-004
        self._max_tokens = 2048  # Gemini limit
        
        genai.configure(api_key=self._api_key)
    
    @property
    def dimension(self) -> int:
        """Get the embedding dimension."""
        return self._dimension
    
    @property
    def model_name(self) -> str:
        """Get the model name."""
        return self._model_name
    
    @property
    def max_tokens(self) -> int:
        """Get maximum tokens per text."""
        return self._max_tokens
    
    def _get_task_type(self, task_type: TaskType) -> str:
        """Convert TaskType to Gemini task type string."""
        mapping = {
            TaskType.RETRIEVAL_DOCUMENT: "retrieval_document",
            TaskType.RETRIEVAL_QUERY: "retrieval_query",
            TaskType.CLUSTERING: "clustering",
            TaskType.CLASSIFICATION: "classification",
        }
        return mapping.get(task_type, "retrieval_document")
    
    def embed(self, text: str, task_type: TaskType = TaskType.RETRIEVAL_DOCUMENT) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            task_type: Type of task for embedding
            
        Returns:
            List of floats representing the embedding
        """
        truncated = self.truncate_text(text)
        
        result = genai.embed_content(
            model=self._model_name,
            content=truncated,
            task_type=self._get_task_type(task_type)
        )
        
        return result['embedding']
    
    def embed_batch(
        self,
        texts: List[str],
        task_type: TaskType = TaskType.RETRIEVAL_DOCUMENT,
        batch_size: int = 100,
        show_progress: bool = True
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple texts.
        
        Note: Gemini API doesn't have native batch endpoint,
        so we call embed() sequentially with rate limiting.
        
        Args:
            texts: List of texts to embed
            task_type: Type of task for embedding
            batch_size: Number of texts per batch (unused for Gemini)
            show_progress: Whether to show progress
            
        Returns:
            List of embeddings
        """
        embeddings = []
        total = len(texts)
        
        for i, text in enumerate(texts):
            embeddings.append(self.embed(text, task_type))
            
            # Rate limiting to avoid API limits
            time.sleep(0.05)
            
            # Progress
            if show_progress and (i + 1) % 10 == 0:
                print(f"  Embedded {i + 1}/{total} texts...")
        
        return embeddings
