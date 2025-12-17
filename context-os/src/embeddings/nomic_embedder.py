"""
Nomic Embed Code embedder for Context OS.

Uses Nomic's open-source code embedding model for local inference.
SOTA performance for code retrieval tasks.

Model: nomic-ai/nomic-embed-text-v1.5 (supports code task type)
"""

from typing import List, Optional
from pathlib import Path
import warnings

from .base import BaseEmbedder, TaskType

# Suppress tokenizer warnings
warnings.filterwarnings("ignore", message=".*huggingface.*")


class NomicCodeEmbedder(BaseEmbedder):
    """
    Local code embedder using Nomic Embed.
    
    Features:
    - SOTA code retrieval performance
    - 8K token context length
    - Local inference (no API costs)
    - Task-specific prefixes for better results
    - GPU acceleration when available
    
    Model variants:
    - nomic-ai/nomic-embed-text-v1.5 (768 dim, general + code)
    - nomic-ai/nomic-embed-code (768 dim, code-optimized) - if available
    """
    
    # Task type prefixes for Nomic models
    TASK_PREFIXES = {
        TaskType.RETRIEVAL_DOCUMENT: "search_document: ",
        TaskType.RETRIEVAL_QUERY: "search_query: ",
        TaskType.CLUSTERING: "clustering: ",
        TaskType.CLASSIFICATION: "classification: ",
    }
    
    def __init__(
        self,
        model_name: str = "nomic-ai/nomic-embed-text-v1.5",
        device: str = "auto",
        trust_remote_code: bool = True,
        cache_dir: Optional[str] = None
    ):
        """
        Initialize Nomic embedder.
        
        Args:
            model_name: HuggingFace model name
            device: Device to use ('cuda', 'cpu', or 'auto')
            trust_remote_code: Whether to trust remote code from HF
            cache_dir: Optional cache directory for model weights
        """
        self._model_name = model_name
        self._device = device
        self._trust_remote_code = trust_remote_code
        self._cache_dir = cache_dir
        
        # Lazy loading
        self._model = None
        self._tokenizer = None
        self._dimension = 768  # Default for nomic models
        self._max_tokens = 8192  # Nomic supports 8K context
    
    def _load_model(self):
        """Lazy load the model and tokenizer."""
        if self._model is not None:
            return
        
        try:
            from sentence_transformers import SentenceTransformer
            import torch
            
            # Determine device
            if self._device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                device = self._device
            
            print(f"Loading Nomic model on {device}...")
            
            # Load model with sentence-transformers
            self._model = SentenceTransformer(
                self._model_name,
                trust_remote_code=self._trust_remote_code,
                device=device,
                cache_folder=self._cache_dir
            )
            
            # Get actual dimension from model
            self._dimension = self._model.get_sentence_embedding_dimension()
            
            print(f"Loaded {self._model_name} (dim={self._dimension}, device={device})")
            
        except ImportError as e:
            raise ImportError(
                "sentence-transformers is required for local embeddings. "
                "Install with: pip install sentence-transformers"
            ) from e
    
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
    
    def _prepare_text(self, text: str, task_type: TaskType) -> str:
        """Add task prefix to text for better embeddings."""
        prefix = self.TASK_PREFIXES.get(task_type, "")
        truncated = self.truncate_text(text)
        return prefix + truncated
    
    def embed(self, text: str, task_type: TaskType = TaskType.RETRIEVAL_DOCUMENT) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            task_type: Type of task for embedding
            
        Returns:
            List of floats representing the embedding
        """
        self._load_model()
        
        prepared = self._prepare_text(text, task_type)
        embedding = self._model.encode(prepared, convert_to_numpy=True)
        
        return embedding.tolist()
    
    def embed_batch(
        self,
        texts: List[str],
        task_type: TaskType = TaskType.RETRIEVAL_DOCUMENT,
        batch_size: int = 32,
        show_progress: bool = True
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple texts with batching.
        
        Args:
            texts: List of texts to embed
            task_type: Type of task for embedding
            batch_size: Number of texts per batch
            show_progress: Whether to show progress bar
            
        Returns:
            List of embeddings
        """
        if not texts:
            return []
        
        self._load_model()
        
        # Prepare all texts with task prefix
        prepared_texts = [self._prepare_text(t, task_type) for t in texts]
        
        # Encode with batching
        embeddings = self._model.encode(
            prepared_texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        
        return embeddings.tolist()
    
    def embed_code(self, code: str, language: str = "python") -> List[float]:
        """
        Embed code with language context.
        
        Args:
            code: Source code to embed
            language: Programming language
            
        Returns:
            Code embedding
        """
        # Add language context for better code understanding
        text = f"```{language}\n{code}\n```"
        return self.embed(text, task_type=TaskType.RETRIEVAL_DOCUMENT)
    
    def embed_code_batch(
        self,
        codes: List[str],
        languages: Optional[List[str]] = None,
        batch_size: int = 32
    ) -> List[List[float]]:
        """
        Embed multiple code snippets with language context.
        
        Args:
            codes: List of source code strings
            languages: Optional list of languages (default: python)
            batch_size: Batch size for encoding
            
        Returns:
            List of code embeddings
        """
        if languages is None:
            languages = ["python"] * len(codes)
        
        texts = [
            f"```{lang}\n{code}\n```"
            for code, lang in zip(codes, languages)
        ]
        
        return self.embed_batch(texts, task_type=TaskType.RETRIEVAL_DOCUMENT, batch_size=batch_size)
