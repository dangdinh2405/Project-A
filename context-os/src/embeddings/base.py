"""
Base embedder class for Context OS.

Defines the interface for all embedding backends.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional
from enum import Enum


@dataclass
class EmbeddingResult:
    """Result from embedding generation."""
    embeddings: List[List[float]]
    model: str
    dimension: int
    tokens_used: Optional[int] = None


class TaskType(str, Enum):
    """Task type for embedding generation."""
    RETRIEVAL_DOCUMENT = "retrieval_document"  # For indexing documents
    RETRIEVAL_QUERY = "retrieval_query"        # For search queries
    CLUSTERING = "clustering"
    CLASSIFICATION = "classification"


class BaseEmbedder(ABC):
    """
    Abstract base class for embedding providers.
    
    All embedding backends must implement this interface.
    """
    
    @property
    @abstractmethod
    def dimension(self) -> int:
        """Get the embedding dimension."""
        pass
    
    @property
    @abstractmethod
    def model_name(self) -> str:
        """Get the model name."""
        pass
    
    @property
    @abstractmethod
    def max_tokens(self) -> int:
        """Get maximum tokens per text."""
        pass
    
    @abstractmethod
    def embed(self, text: str, task_type: TaskType = TaskType.RETRIEVAL_DOCUMENT) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            task_type: Type of task for embedding
            
        Returns:
            List of floats representing the embedding
        """
        pass
    
    @abstractmethod
    def embed_batch(
        self, 
        texts: List[str], 
        task_type: TaskType = TaskType.RETRIEVAL_DOCUMENT,
        batch_size: int = 32,
        show_progress: bool = True
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple texts.
        
        Args:
            texts: List of texts to embed
            task_type: Type of task for embedding
            batch_size: Number of texts per batch
            show_progress: Whether to show progress bar
            
        Returns:
            List of embeddings
        """
        pass
    
    def embed_query(self, query: str) -> List[float]:
        """
        Generate embedding for a search query.
        
        Uses retrieval_query task type for better search performance.
        """
        return self.embed(query, task_type=TaskType.RETRIEVAL_QUERY)
    
    def embed_documents(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Generate embeddings for documents (for indexing).
        
        Uses retrieval_document task type.
        """
        return self.embed_batch(texts, task_type=TaskType.RETRIEVAL_DOCUMENT, batch_size=batch_size)
    
    def truncate_text(self, text: str, max_chars: int = None) -> str:
        """Truncate text to fit within token limits."""
        if max_chars is None:
            # Approximate: 1 token ≈ 4 characters for code
            max_chars = self.max_tokens * 4
        
        if len(text) > max_chars:
            return text[:max_chars]
        return text
