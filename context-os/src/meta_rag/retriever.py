"""
Meta-RAG Retriever - Full Meta-RAG orchestrator with iterative refinement.

Combines:
- Query Decomposition
- Hybrid Search
- Self-Reflection Loop
- Cross-Encoder Reranking
- Confidence Scoring
"""

from pathlib import Path
from typing import List, Optional, Any
from dataclasses import dataclass, field
import time

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import (
    SearchResult, RetrievalResult, RetrievalStrategy, 
    ConfidenceScore
)
from .decomposer import QueryDecomposer
from .reflection import ReflectionAgent, ReflectionAction, ReflectionResult


@dataclass
class MetaRAGConfig:
    """Configuration for Meta-RAG retriever."""
    max_iterations: int = 3
    confidence_threshold: float = 0.7
    enable_decomposition: bool = True
    enable_reranking: bool = True
    enable_expansion: bool = True
    top_k: int = 20
    rerank_top_k: int = 10
    verbose: bool = False


@dataclass
class MetaRAGResult:
    """Result from Meta-RAG retrieval."""
    results: List[SearchResult]
    confidence: ConfidenceScore
    iterations: int
    strategy_used: str
    final_query: str
    reflection_log: List[str] = field(default_factory=list)
    retrieval_time_ms: float = 0.0
    decomposed: bool = False
    
    @property
    def is_high_confidence(self) -> bool:
        return self.confidence.overall >= 0.7
    
    def to_retrieval_result(self) -> RetrievalResult:
        """Convert to standard RetrievalResult."""
        return RetrievalResult(
            results=self.results,
            strategy_used=RetrievalStrategy.HYBRID,
            query=self.final_query,
            total_found=len(self.results),
            retrieval_time_ms=self.retrieval_time_ms,
            metadata={
                "meta_rag": True,
                "iterations": self.iterations,
                "confidence": self.confidence.overall
            }
        )


class MetaRAGRetriever:
    """
    Full Meta-RAG retriever with iterative refinement.
    
    Pipeline:
    1. Check if query needs decomposition
    2. Initial hybrid retrieval
    3. Score confidence
    4. If low confidence → reflect → refine → retry
    5. Rerank final results
    6. Return with confidence score
    
    Example:
        retriever = MetaRAGRetriever(
            hybrid_retriever=hybrid,
            decomposer=QueryDecomposer(),
            reflection=ReflectionAgent(),
            uncertainty=UncertaintyDetector()
        )
        
        result = retriever.retrieve("How does authentication work?")
        
        if result.is_high_confidence:
            print(f"Found {len(result.results)} results with {result.iterations} iterations")
        else:
            print(f"Low confidence: {result.confidence.reasoning}")
    """
    
    def __init__(
        self,
        hybrid_retriever: Any,
        decomposer: Optional[QueryDecomposer] = None,
        reflection: Optional[ReflectionAgent] = None,
        uncertainty: Optional[Any] = None,
        reranker: Optional[Any] = None,
        expander: Optional[Any] = None,
        config: Optional[MetaRAGConfig] = None
    ):
        """
        Initialize Meta-RAG retriever.
        
        Args:
            hybrid_retriever: HybridRetriever instance
            decomposer: QueryDecomposer for breaking complex queries
            reflection: ReflectionAgent for self-reflection
            uncertainty: UncertaintyDetector for confidence scoring
            reranker: CrossEncoderReranker for reranking
            expander: QueryExpander for keyword expansion
            config: Meta-RAG configuration
        """
        self.hybrid = hybrid_retriever
        self.decomposer = decomposer or QueryDecomposer()
        self.reflection = reflection or ReflectionAgent()
        self.uncertainty = uncertainty
        self.reranker = reranker
        self.expander = expander
        self.config = config or MetaRAGConfig()
        
        # Update reflection agent with config
        self.reflection.max_attempts = self.config.max_iterations
        self.reflection.confidence_threshold = self.config.confidence_threshold
    
    def retrieve(self, query: str) -> MetaRAGResult:
        """
        Perform Meta-RAG retrieval with iterative refinement.
        
        Args:
            query: Search query
            
        Returns:
            MetaRAGResult with results, confidence, and metadata
        """
        start_time = time.time()
        reflection_log = []
        current_query = query
        attempt = 0
        best_result = None
        best_confidence = ConfidenceScore(overall=0.0)
        
        self._log(f"Starting Meta-RAG retrieval: {query[:50]}...")
        
        # Step 1: Check for query decomposition
        if self.config.enable_decomposition and self.decomposer.is_complex(query):
            self._log("Query is complex - decomposing...")
            sub_queries = self.decomposer.decompose(query)
            reflection_log.append(f"Decomposed into {len(sub_queries)} sub-queries")
            
            if len(sub_queries) > 1:
                return self._retrieve_decomposed(
                    query, sub_queries, start_time, reflection_log
                )
        
        # Step 2: Iterative retrieval loop
        while attempt < self.config.max_iterations:
            attempt += 1
            self._log(f"Iteration {attempt}: searching '{current_query[:40]}...'")
            
            # Retrieve
            retrieval_result = self._do_retrieval(current_query)
            
            # Score confidence
            confidence = self._score_confidence(current_query, retrieval_result)
            reflection_log.append(
                f"Iter {attempt}: confidence={confidence.overall:.2f}, "
                f"results={len(retrieval_result.results)}"
            )
            
            # Track best result
            if confidence.overall > best_confidence.overall:
                best_result = retrieval_result
                best_confidence = confidence
            
            # Reflect and decide
            reflection = self.reflection.reflect(
                current_query, retrieval_result, confidence, attempt
            )
            reflection_log.append(f"Action: {reflection.action.value} - {reflection.reasoning[:50]}")
            
            # Act on reflection
            if reflection.action == ReflectionAction.ANSWER:
                self._log(f"Confident enough ({confidence.overall:.2f}) - done!")
                break
            
            elif reflection.action == ReflectionAction.GIVE_UP:
                self._log(f"Max attempts reached - using best result")
                break
            
            elif reflection.action == ReflectionAction.REFINE_QUERY:
                if reflection.refined_query:
                    current_query = reflection.refined_query
                    self._log(f"Refined query: {current_query[:40]}...")
            
            elif reflection.action == ReflectionAction.EXPAND_SEARCH:
                if self.expander and self.config.enable_expansion:
                    expanded = self.expander.expand(current_query)
                    if len(expanded) > 1:
                        # Merge expanded queries
                        current_query = " ".join(expanded[:3])
                        self._log(f"Expanded to: {current_query[:40]}...")
                elif reflection.suggestions:
                    current_query = f"{current_query} {' '.join(reflection.suggestions[:2])}"
            
            elif reflection.action == ReflectionAction.DECOMPOSE:
                # Late decomposition
                sub_queries = self.decomposer.decompose(current_query)
                if len(sub_queries) > 1:
                    return self._retrieve_decomposed(
                        query, sub_queries, start_time, reflection_log
                    )
        
        # Step 3: Rerank if enabled
        final_results = best_result.results if best_result else []
        if self.reranker and self.config.enable_reranking and final_results:
            self._log("Reranking results...")
            final_results = self.reranker.rerank(
                query, final_results, top_k=self.config.rerank_top_k
            )
        
        # Build result
        return MetaRAGResult(
            results=final_results,
            confidence=best_confidence,
            iterations=attempt,
            strategy_used="meta_rag_iterative",
            final_query=current_query,
            reflection_log=reflection_log,
            retrieval_time_ms=(time.time() - start_time) * 1000,
            decomposed=False
        )
    
    def _retrieve_decomposed(
        self,
        original_query: str,
        sub_queries: List[str],
        start_time: float,
        reflection_log: List[str]
    ) -> MetaRAGResult:
        """Handle decomposed query retrieval."""
        sub_results = []
        
        for i, sub_q in enumerate(sub_queries):
            self._log(f"Sub-query {i+1}/{len(sub_queries)}: {sub_q[:40]}...")
            result = self._do_retrieval(sub_q)
            sub_results.append(result)
        
        # Merge with RRF
        merged = self.decomposer.merge_results(sub_results)
        
        # Score confidence on merged
        confidence = self._score_confidence(original_query, merged)
        reflection_log.append(
            f"Merged {len(sub_queries)} sub-queries: {len(merged.results)} results, "
            f"confidence={confidence.overall:.2f}"
        )
        
        # Rerank merged results
        final_results = merged.results
        if self.reranker and self.config.enable_reranking and final_results:
            final_results = self.reranker.rerank(
                original_query, final_results, top_k=self.config.rerank_top_k
            )
        
        return MetaRAGResult(
            results=final_results,
            confidence=confidence,
            iterations=1,
            strategy_used="meta_rag_decomposed",
            final_query=original_query,
            reflection_log=reflection_log,
            retrieval_time_ms=(time.time() - start_time) * 1000,
            decomposed=True
        )
    
    def _do_retrieval(self, query: str) -> RetrievalResult:
        """Perform hybrid retrieval."""
        result = self.hybrid.hybrid_search(
            query=query,
            entity_names=None,
            config=None
        )
        return result
    
    def _score_confidence(
        self, 
        query: str, 
        result: RetrievalResult
    ) -> ConfidenceScore:
        """Score confidence of results."""
        if self.uncertainty:
            return self.uncertainty.score_retrieval(query, result)
        else:
            # Simple scoring based on result count and scores
            if not result.results:
                return ConfidenceScore(
                    overall=0.1,
                    reasoning="No results found"
                )
            
            # Average score
            avg_score = sum(r.score for r in result.results) / len(result.results)
            
            # Count factor
            count_factor = min(len(result.results) / 10, 1.0)
            
            # Top score factor
            top_score = result.results[0].score if result.results else 0
            
            overall = (avg_score * 0.4 + count_factor * 0.3 + top_score * 0.3)
            overall = max(0.0, min(1.0, overall))
            
            return ConfidenceScore(
                overall=overall,
                components={
                    "avg_score": avg_score,
                    "count_factor": count_factor,
                    "top_score": top_score
                },
                reasoning=f"Based on {len(result.results)} results with avg score {avg_score:.2f}"
            )
    
    def _log(self, msg: str):
        """Log if verbose."""
        if self.config.verbose:
            print(f"[MetaRAG] {msg}")
    
    def simple_retrieve(self, query: str, top_k: int = 10) -> List[SearchResult]:
        """
        Simple retrieval without full Meta-RAG loop.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of SearchResults
        """
        result = self.hybrid.hybrid_search(query)
        results = result.results[:top_k]
        
        if self.reranker:
            results = self.reranker.rerank(query, results, top_k=top_k)
        
        return results
