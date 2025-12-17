"""
Hybrid retriever combining vector and graph search.

Uses Reciprocal Rank Fusion for score combination.
"""

from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import SearchResult, RetrievalResult, RetrievalStrategy, NodeType
from config import get_settings


@dataclass
class HybridSearchConfig:
    """Configuration for hybrid search."""
    vector_weight: float = 0.6
    graph_weight: float = 0.4
    vector_limit: int = 200  # No practical limit
    graph_depth: int = 3
    rerank: bool = True
    min_score: float = -999.0  # Accept all scores


class HybridRetriever:
    """
    Hybrid retriever combining multiple search strategies.
    
    Supports:
    - Vector search (semantic similarity)
    - Graph search (structural relationships)
    - Trace search (runtime behavior)
    - Combined hybrid search with RRF
    """
    
    def __init__(
        self,
        vector_store: Optional[Any] = None,
        graph_store: Optional[Any] = None,
        trace_collector: Optional[Any] = None
    ):
        """
        Initialize the hybrid retriever.
        
        Args:
            vector_store: VectorStore instance
            graph_store: CodeGraph instance
            trace_collector: TraceCollector instance
        """
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.trace_collector = trace_collector
        self.config = HybridSearchConfig()
    
    def _reciprocal_rank_fusion(
        self, 
        result_lists: List[List[SearchResult]],
        k: int = 60
    ) -> List[SearchResult]:
        """
        Combine multiple result lists using Reciprocal Rank Fusion.
        
        Args:
            result_lists: List of ranked result lists
            k: RRF constant (default 60)
            
        Returns:
            Combined and reranked results
        """
        # Calculate RRF scores
        rrf_scores: Dict[str, float] = {}
        result_map: Dict[str, SearchResult] = {}
        
        for results in result_lists:
            for rank, result in enumerate(results, 1):
                node_id = result.node_id
                
                # RRF formula: 1 / (k + rank)
                rrf_scores[node_id] = rrf_scores.get(node_id, 0) + 1 / (k + rank)
                
                # Keep the result with best original score
                if node_id not in result_map or result.score > result_map[node_id].score:
                    result_map[node_id] = result
        
        # Sort by RRF score
        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        
        # Update scores and return
        combined = []
        for node_id in sorted_ids:
            result = result_map[node_id]
            # Normalize RRF score
            result.score = rrf_scores[node_id] * 10  # Scale for readability
            combined.append(result)
        
        return combined
    
    def vector_search(
        self, 
        query: str, 
        limit: int = 10,
        filter_type: Optional[NodeType] = None
    ) -> List[SearchResult]:
        """
        Perform vector-based semantic search.
        
        Args:
            query: Search query
            limit: Maximum results
            filter_type: Optional node type filter
            
        Returns:
            List of SearchResults
        """
        if not self.vector_store:
            return []
        
        vector_results = self.vector_store.search(
            query=query,
            limit=limit,
            filter_type=filter_type
        )
        
        return self.vector_store.to_search_results(vector_results)
    
    def graph_search(
        self, 
        entity_names: List[str],
        search_type: str = "callers",
        depth: int = 2
    ) -> List[SearchResult]:
        """
        Perform graph-based structural search.
        
        Args:
            entity_names: Names of entities to search from
            search_type: Type of graph search (callers, callees, imports)
            depth: Traversal depth
            
        Returns:
            List of SearchResults
        """
        if not self.graph_store:
            return []
        
        results = []
        
        for name in entity_names:
            # Find nodes by name
            nodes = self.graph_store.find_by_name(name)
            
            for node in nodes:
                # Get related nodes based on search type
                related = []
                
                if search_type == "callers":
                    related = self.graph_store.find_callers(node.id)
                elif search_type == "callees":
                    related = self.graph_store.find_callees(node.id)
                elif search_type == "imports":
                    related = self.graph_store.find_imports(node.id)
                elif search_type == "children":
                    related = self.graph_store.find_children(node.id)
                
                # Convert to SearchResults
                for i, rel in enumerate(related):
                    results.append(SearchResult(
                        node_id=rel.id,
                        content=rel.content[:500] if rel.content else "",
                        score=1.0 / (i + 1),  # Decay by distance
                        node_type=NodeType(rel.node_type) if rel.node_type else NodeType.FUNCTION,
                        file_path=rel.file_path,
                        name=rel.name,
                        start_line=rel.start_line,
                        end_line=rel.end_line,
                        metadata={"search_type": search_type, "from": name}
                    ))
        
        return results
    
    def trace_search(
        self, 
        query: str,
        include_slow: bool = True,
        include_errors: bool = True
    ) -> List[SearchResult]:
        """
        Search through execution traces.
        
        Args:
            query: Search query (function name, etc.)
            include_slow: Include slow operations
            include_errors: Include error traces
            
        Returns:
            List of SearchResults
        """
        if not self.trace_collector:
            return []
        
        results = []
        
        # Search for slow operations
        if include_slow:
            slow_spans = self.trace_collector.get_slow_operations(threshold_ms=500)
            for i, span in enumerate(slow_spans[:10]):
                if query.lower() in span.operation_name.lower():
                    results.append(SearchResult(
                        node_id=span.span_id,
                        content=f"Slow operation: {span.operation_name} ({span.duration_ms:.2f}ms)",
                        score=1.0 / (i + 1),
                        node_type=NodeType.FUNCTION,
                        file_path=span.attributes.get("file", ""),
                        name=span.operation_name,
                        start_line=0,
                        end_line=0,
                        metadata={
                            "trace_type": "slow",
                            "duration_ms": span.duration_ms,
                            "status": span.status
                        }
                    ))
        
        # Search for errors
        if include_errors:
            error_spans = self.trace_collector.get_error_spans()
            for i, span in enumerate(error_spans[:10]):
                if query.lower() in span.operation_name.lower():
                    results.append(SearchResult(
                        node_id=span.span_id,
                        content=f"Error in: {span.operation_name} - {span.attributes.get('status_message', '')}",
                        score=1.0 / (i + 1),
                        node_type=NodeType.FUNCTION,
                        file_path=span.attributes.get("file", ""),
                        name=span.operation_name,
                        start_line=0,
                        end_line=0,
                        metadata={
                            "trace_type": "error",
                            "status": span.status,
                            "events": span.events
                        }
                    ))
        
        return results
    
    def hybrid_search(
        self,
        query: str,
        entity_names: Optional[List[str]] = None,
        config: Optional[HybridSearchConfig] = None
    ) -> RetrievalResult:
        """
        Perform hybrid search combining vector and graph.
        
        Args:
            query: Search query
            entity_names: Optional entity names for graph search
            config: Optional search configuration
            
        Returns:
            RetrievalResult with combined results
        """
        import time
        start_time = time.time()
        
        cfg = config or self.config
        result_lists = []
        
        # Vector search
        if self.vector_store:
            vector_results = self.vector_search(query, limit=cfg.vector_limit)
            if vector_results:
                result_lists.append(vector_results)
        
        # Graph search if entities provided
        if self.graph_store and entity_names:
            graph_results = self.graph_search(entity_names, "callers")
            if graph_results:
                result_lists.append(graph_results)
        
        # Combine results
        if result_lists:
            if cfg.rerank and len(result_lists) > 1:
                combined = self._reciprocal_rank_fusion(result_lists)
            else:
                # Just concatenate if single source
                combined = []
                for results in result_lists:
                    combined.extend(results)
        else:
            combined = []
        
        # Filter by minimum score
        if cfg.min_score > 0:
            combined = [r for r in combined if r.score >= cfg.min_score]
        
        elapsed = (time.time() - start_time) * 1000
        
        return RetrievalResult(
            results=combined[:100],  # Return up to 100 results
            strategy_used=RetrievalStrategy.HYBRID,
            query=query,
            total_found=len(combined),
            retrieval_time_ms=elapsed,
            metadata={
                "vector_count": len(result_lists[0]) if result_lists else 0,
                "graph_count": len(result_lists[1]) if len(result_lists) > 1 else 0,
                "entities": entity_names or []
            }
        )
    
    def advanced_search(
        self,
        query: str,
        codebase_dna: Optional[Any] = None,
        expander: Optional[Any] = None,
        reranker: Optional[Any] = None,
        enricher: Optional[Any] = None,
        entity_names: Optional[List[str]] = None
    ) -> RetrievalResult:
        """
        Advanced search with query expansion, reranking, and context enrichment.
        
        Full pipeline:
        1. Query Expansion (using Codebase DNA)
        2. Multi-query search
        3. RRF fusion
        4. Cross-encoder reranking
        5. Context enrichment (parent/siblings)
        
        Args:
            query: Original user query
            codebase_dna: Codebase DNA for query expansion
            expander: QueryExpander instance
            reranker: CrossEncoderReranker instance
            enricher: ContextEnricher instance
            entity_names: Optional entity names for graph search
            
        Returns:
            RetrievalResult with fully processed results
        """
        import time
        start_time = time.time()
        settings = get_settings()
        
        # Step 1: Query Expansion
        search_queries = [query]
        if expander and settings.query_expansion_enabled:
            expanded = expander.expand(
                query, 
                codebase_dna,
                max_expansions=settings.query_expansion_max
            )
            search_queries = expanded
            print(f"[Advanced] Expanded to {len(search_queries)} queries")
        
        # Step 2: Multi-query search
        all_result_lists = []
        for q in search_queries:
            # Vector search for each query
            if self.vector_store:
                results = self.vector_search(q, limit=settings.reranker_top_k_input)
                if results:
                    all_result_lists.append(results)
        
        # Add graph search results
        if self.graph_store and entity_names:
            graph_results = self.graph_search(entity_names, "callers")
            if graph_results:
                all_result_lists.append(graph_results)
        
        # Step 3: RRF Fusion
        if not all_result_lists:
            return RetrievalResult(
                results=[],
                strategy_used=RetrievalStrategy.HYBRID,
                query=query,
                total_found=0,
                retrieval_time_ms=(time.time() - start_time) * 1000
            )
        
        combined = self._reciprocal_rank_fusion(all_result_lists)
        print(f"[Advanced] RRF combined {len(combined)} results")
        
        # Step 4: Reranking
        if reranker and combined:
            combined = reranker.rerank(
                query,
                combined[:settings.reranker_top_k_input],
                top_k=settings.reranker_top_k_output
            )
            print(f"[Advanced] Reranked to {len(combined)} results")
        
        # Step 5: Context Enrichment
        if enricher and settings.use_graph_context:
            combined = enricher.enrich(
                combined,
                include_parent=True,
                include_siblings=True,
                include_callers=True
            )
            print(f"[Advanced] Enriched with graph context")
        
        elapsed = (time.time() - start_time) * 1000
        
        return RetrievalResult(
            results=combined,
            strategy_used=RetrievalStrategy.HYBRID,
            query=query,
            total_found=len(combined),
            retrieval_time_ms=elapsed,
            metadata={
                "expanded_queries": search_queries,
                "reranked": reranker is not None,
                "enriched": enricher is not None,
                "entities": entity_names or []
            }
        )
    
    def search(
        self,
        query: str,
        strategy: RetrievalStrategy,
        entity_names: Optional[List[str]] = None,
        **kwargs
    ) -> RetrievalResult:
        """
        Execute search with specified strategy.
        
        Args:
            query: Search query
            strategy: Retrieval strategy to use
            entity_names: Optional entity names
            **kwargs: Additional strategy-specific parameters
            
        Returns:
            RetrievalResult
        """
        import time
        start_time = time.time()
        
        results = []
        
        if strategy == RetrievalStrategy.VECTOR_SEARCH:
            results = self.vector_search(
                query, 
                limit=kwargs.get("limit", 10),
                filter_type=kwargs.get("filter_type")
            )
            
        elif strategy == RetrievalStrategy.GRAPH_TRAVERSAL:
            if entity_names:
                results = self.graph_search(
                    entity_names,
                    search_type=kwargs.get("search_type", "callers"),
                    depth=kwargs.get("depth", 2)
                )
                
        elif strategy == RetrievalStrategy.TRACE_ANALYSIS:
            results = self.trace_search(
                query,
                include_slow=kwargs.get("include_slow", True),
                include_errors=kwargs.get("include_errors", True)
            )
            
        elif strategy == RetrievalStrategy.HYBRID:
            return self.hybrid_search(query, entity_names)
        
        elapsed = (time.time() - start_time) * 1000
        
        return RetrievalResult(
            results=results,
            strategy_used=strategy,
            query=query,
            total_found=len(results),
            retrieval_time_ms=elapsed
        )
    
    def expand_with_context(
        self, 
        results: List[SearchResult],
        include_callers: bool = True,
        include_callees: bool = True,
        max_expansion: int = 5
    ) -> List[SearchResult]:
        """
        Expand search results with related context.
        
        Adds callers/callees to help understand code relationships.
        """
        if not self.graph_store:
            return results
        
        expanded = list(results)
        seen_ids = {r.node_id for r in results}
        
        for result in results[:5]:  # Expand top 5 only
            if include_callers:
                callers = self.graph_store.find_callers(result.node_id)
                for caller in callers[:max_expansion]:
                    if caller.id not in seen_ids:
                        expanded.append(SearchResult(
                            node_id=caller.id,
                            content=caller.content[:300] if caller.content else "",
                            score=result.score * 0.5,  # Lower score for expanded
                            node_type=NodeType(caller.node_type) if caller.node_type else NodeType.FUNCTION,
                            file_path=caller.file_path,
                            name=caller.name,
                            start_line=caller.start_line,
                            end_line=caller.end_line,
                            metadata={"expanded_from": result.node_id, "relation": "caller"}
                        ))
                        seen_ids.add(caller.id)
            
            if include_callees:
                callees = self.graph_store.find_callees(result.node_id)
                for callee in callees[:max_expansion]:
                    if callee.id not in seen_ids:
                        expanded.append(SearchResult(
                            node_id=callee.id,
                            content=callee.content[:300] if callee.content else "",
                            score=result.score * 0.5,
                            node_type=NodeType(callee.node_type) if callee.node_type else NodeType.FUNCTION,
                            file_path=callee.file_path,
                            name=callee.name,
                            start_line=callee.start_line,
                            end_line=callee.end_line,
                            metadata={"expanded_from": result.node_id, "relation": "callee"}
                        ))
                        seen_ids.add(callee.id)
        
        return expanded
