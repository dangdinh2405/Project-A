"""
Cross-Encoder Reranker - Reranks search results using semantic relevance.

Uses BGE-reranker-v2-m3 for high-quality reranking.
"""

from pathlib import Path
from typing import List, Optional, Tuple
import time

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import SearchResult
from config import get_settings

try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except ImportError:
    CROSS_ENCODER_AVAILABLE = False


class CrossEncoderReranker:
    """
    Reranks search results using a cross-encoder model.
    
    Features:
    - High-quality semantic relevance scoring
    - GPU acceleration support
    - Batch processing for efficiency
    """
    
    # Available models (quality vs speed tradeoff)
    MODELS = {
        "high_quality": "BAAI/bge-reranker-v2-m3",      # Best quality, slower
        "balanced": "BAAI/bge-reranker-base",           # Good balance
        "fast": "cross-encoder/ms-marco-MiniLM-L-6-v2"  # Fast, lower quality
    }
    
    def __init__(
        self, 
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: Optional[str] = None,
        batch_size: int = 32
    ):
        """
        Initialize the reranker.
        
        Args:
            model_name: HuggingFace model name or preset key
            device: Device to use ('cuda', 'cpu', or None for auto)
            batch_size: Batch size for inference
        """
        if not CROSS_ENCODER_AVAILABLE:
            raise ImportError(
                "sentence-transformers not installed. "
                "Run: pip install sentence-transformers"
            )
        
        # Resolve model name
        actual_model = self.MODELS.get(model_name, model_name)
        
        # Determine device
        if device is None:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"[Reranker] Loading {actual_model} on {device}...")
        self.model = CrossEncoder(actual_model, device=device)
        self.batch_size = batch_size
        self.device = device
        self._model_name = actual_model
    
    def rerank(
        self, 
        query: str, 
        results: List[SearchResult],
        top_k: int = 10
    ) -> List[SearchResult]:
        """
        Rerank results based on semantic relevance to query.
        
        Args:
            query: Original search query
            results: Candidate results from initial retrieval
            top_k: Number of top results to return
            
        Returns:
            Top-k results sorted by relevance score
        """
        if not results:
            return []
        
        start_time = time.time()
        
        # Create query-document pairs
        pairs = self._create_pairs(query, results)
        
        # Get relevance scores in batches
        scores = self._predict_batch(pairs)
        
        # Combine results with scores
        scored_results = list(zip(results, scores))
        
        # Sort by score (descending)
        scored_results.sort(key=lambda x: x[1], reverse=True)
        
        # Update scores and return top-k
        reranked = []
        for result, score in scored_results[:top_k]:
            # Create copy to avoid modifying original
            reranked_result = SearchResult(
                node_id=result.node_id,
                content=result.content,
                score=float(score),  # Use reranker score
                node_type=result.node_type,
                file_path=result.file_path,
                name=result.name,
                start_line=result.start_line,
                end_line=result.end_line,
                metadata={
                    **result.metadata,
                    "reranked": True,
                    "original_score": result.score,
                    "reranker_model": self._model_name
                }
            )
            reranked.append(reranked_result)
        
        elapsed = (time.time() - start_time) * 1000
        print(f"[Reranker] Reranked {len(results)} -> {top_k} in {elapsed:.2f}ms")
        
        return reranked
    
    def _create_pairs(
        self, 
        query: str, 
        results: List[SearchResult]
    ) -> List[Tuple[str, str]]:
        """Create query-document pairs for scoring."""
        pairs = []
        
        for result in results:
            # Build document text with context
            doc_parts = []
            
            # Add name/signature
            if result.name:
                doc_parts.append(f"Name: {result.name}")
            
            # Add file path for context
            if result.file_path:
                doc_parts.append(f"File: {Path(result.file_path).name}")
            
            # Add content
            content = result.content
            if len(content) > 2000:
                content = content[:2000] + "..."
            doc_parts.append(content)
            
            doc_text = "\n".join(doc_parts)
            pairs.append((query, doc_text))
        
        return pairs
    
    def _predict_batch(self, pairs: List[Tuple[str, str]]) -> List[float]:
        """Predict scores in batches for efficiency."""
        all_scores = []
        
        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i:i + self.batch_size]
            batch_scores = self.model.predict(batch)
            all_scores.extend(batch_scores.tolist())
        
        return all_scores
    
    def rerank_with_context(
        self,
        query: str,
        results: List[SearchResult],
        context: str,
        top_k: int = 10
    ) -> List[SearchResult]:
        """
        Rerank with additional context (e.g., conversation history).
        
        Args:
            query: Search query
            results: Candidate results
            context: Additional context to consider
            top_k: Number of results to return
            
        Returns:
            Reranked results
        """
        # Prepend context to query
        enhanced_query = f"{context}\n\nCurrent query: {query}"
        return self.rerank(enhanced_query, results, top_k)
    
    def score_single(self, query: str, document: str) -> float:
        """
        Score a single query-document pair.
        
        Args:
            query: Search query
            document: Document text
            
        Returns:
            Relevance score
        """
        score = self.model.predict([(query, document)])
        return float(score[0])


class FallbackReranker:
    """
    Simple reranker fallback when cross-encoder is not available.
    
    Uses basic keyword matching and score normalization.
    """
    
    def __init__(self):
        """Initialize fallback reranker."""
        print("[Reranker] Using fallback keyword-based reranker")
    
    def rerank(
        self, 
        query: str, 
        results: List[SearchResult],
        top_k: int = 10
    ) -> List[SearchResult]:
        """Simple keyword-based reranking."""
        query_terms = set(query.lower().split())
        
        scored_results = []
        for result in results:
            # Count keyword matches
            content_lower = result.content.lower()
            name_lower = result.name.lower() if result.name else ""
            
            matches = sum(
                1 for term in query_terms 
                if term in content_lower or term in name_lower
            )
            
            # Combine with original score
            combined_score = result.score + (matches * 0.1)
            
            reranked_result = SearchResult(
                node_id=result.node_id,
                content=result.content,
                score=combined_score,
                node_type=result.node_type,
                file_path=result.file_path,
                name=result.name,
                start_line=result.start_line,
                end_line=result.end_line,
                metadata={**result.metadata, "reranked": True, "fallback": True}
            )
            scored_results.append(reranked_result)
        
        # Sort and return top-k
        scored_results.sort(key=lambda x: x.score, reverse=True)
        return scored_results[:top_k]


def get_reranker(
    model_name: str = "BAAI/bge-reranker-v2-m3",
    device: Optional[str] = None
):
    """
    Get a reranker instance, with fallback if cross-encoder not available.
    
    Args:
        model_name: Model to use
        device: Device for inference
        
    Returns:
        Reranker instance
    """
    if CROSS_ENCODER_AVAILABLE:
        try:
            return CrossEncoderReranker(model_name, device)
        except Exception as e:
            print(f"[Reranker] Failed to load cross-encoder: {e}")
    
    return FallbackReranker()
