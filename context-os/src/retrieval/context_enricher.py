"""
Context Enricher - Enriches search results with parent and graph context.

Adds class context, sibling methods, and relationship information.
"""

from pathlib import Path
from typing import List, Optional, Dict, Any, Set

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import SearchResult, NodeType


class ContextEnricher:
    """
    Enriches search results with contextual information from the code graph.
    
    Features:
    - Parent context (class/module containing the function)
    - Sibling context (related methods in same class)
    - Caller/callee relationships
    - File-level context
    """
    
    def __init__(
        self, 
        graph_store: Optional["CodeGraph"] = None,
        vector_store: Optional["VectorStore"] = None
    ):
        """
        Initialize context enricher.
        
        Args:
            graph_store: CodeGraph instance for relationship queries
            vector_store: VectorStore for additional context retrieval
        """
        self.graph_store = graph_store
        self.vector_store = vector_store
    
    def enrich(
        self, 
        results: List[SearchResult],
        include_parent: bool = True,
        include_siblings: bool = True,
        include_callers: bool = False,
        include_callees: bool = False,
        max_siblings: int = 5
    ) -> List[SearchResult]:
        """
        Enrich results with graph context.
        
        Args:
            results: Search results to enrich
            include_parent: Add parent class/module context
            include_siblings: Add sibling methods
            include_callers: Add caller information
            include_callees: Add callee information
            max_siblings: Maximum sibling names to include
            
        Returns:
            Enriched search results
        """
        if not self.graph_store:
            return results
        
        enriched = []
        
        for result in results:
            enriched_result = self._enrich_single(
                result,
                include_parent=include_parent,
                include_siblings=include_siblings,
                include_callers=include_callers,
                include_callees=include_callees,
                max_siblings=max_siblings
            )
            enriched.append(enriched_result)
        
        return enriched
    
    def _enrich_single(
        self,
        result: SearchResult,
        include_parent: bool,
        include_siblings: bool,
        include_callers: bool,
        include_callees: bool,
        max_siblings: int
    ) -> SearchResult:
        """Enrich a single result."""
        # Copy metadata to avoid mutation
        metadata = dict(result.metadata) if result.metadata else {}
        
        # Get parent context
        if include_parent:
            parent = self.graph_store.find_parent(result.node_id)
            if parent:
                metadata["parent_id"] = parent.id
                metadata["parent_name"] = parent.name
                metadata["parent_type"] = parent.node_type
                metadata["parent_file"] = parent.file_path
                
                # Get parent signature if available
                if hasattr(parent, 'properties') and parent.properties:
                    metadata["parent_signature"] = parent.properties.get("signature")
        
        # Get siblings
        if include_siblings and metadata.get("parent_id"):
            siblings = self.graph_store.find_children(metadata["parent_id"])
            sibling_names = [
                s.name for s in siblings 
                if s.id != result.node_id
            ][:max_siblings]
            metadata["siblings"] = sibling_names
            metadata["sibling_count"] = len(siblings) - 1
        
        # Get callers
        if include_callers:
            callers = self.graph_store.find_callers(result.node_id)
            metadata["callers"] = [c.name for c in callers[:5]]
            metadata["caller_count"] = len(callers)
        
        # Get callees
        if include_callees:
            callees = self.graph_store.find_callees(result.node_id)
            metadata["callees"] = [c.name for c in callees[:5]]
            metadata["callee_count"] = len(callees)
        
        # Create enriched result
        return SearchResult(
            node_id=result.node_id,
            content=result.content,
            score=result.score,
            node_type=result.node_type,
            file_path=result.file_path,
            name=result.name,
            start_line=result.start_line,
            end_line=result.end_line,
            metadata=metadata
        )
    
    def build_full_context(
        self, 
        result: SearchResult,
        include_code: bool = True,
        max_context_length: int = 3000
    ) -> str:
        """
        Build a comprehensive context string for LLM.
        
        Args:
            result: Enriched search result
            include_code: Whether to include the full code
            max_context_length: Maximum context length
            
        Returns:
            Formatted context string
        """
        parts = []
        metadata = result.metadata or {}
        
        # File context
        if result.file_path:
            parts.append(f"// File: {Path(result.file_path).name}")
        
        # Parent context
        if metadata.get("parent_name"):
            parent_type = metadata.get("parent_type", "container")
            parent_sig = metadata.get("parent_signature")
            if parent_sig:
                parts.append(f"// In {parent_type}: {parent_sig}")
            else:
                parts.append(f"// In {parent_type}: {metadata['parent_name']}")
        
        # Siblings context
        if metadata.get("siblings"):
            siblings = metadata["siblings"]
            total = metadata.get("sibling_count", len(siblings))
            if total > len(siblings):
                parts.append(f"// Related methods: {', '.join(siblings)} (+{total - len(siblings)} more)")
            else:
                parts.append(f"// Related methods: {', '.join(siblings)}")
        
        # Callers/callees
        if metadata.get("callers"):
            parts.append(f"// Called by: {', '.join(metadata['callers'][:3])}")
        if metadata.get("callees"):
            parts.append(f"// Calls: {', '.join(metadata['callees'][:3])}")
        
        # Add separator
        if parts:
            parts.append("")
        
        # Add the actual code
        if include_code:
            content = result.content
            available_length = max_context_length - sum(len(p) for p in parts) - 100
            if len(content) > available_length:
                content = content[:available_length] + "\n// ... (truncated)"
            parts.append(content)
        
        return "\n".join(parts)
    
    def build_multi_context(
        self, 
        results: List[SearchResult],
        max_total_length: int = 10000
    ) -> str:
        """
        Build context from multiple results for LLM.
        
        Args:
            results: List of enriched results
            max_total_length: Maximum total context length
            
        Returns:
            Combined context string
        """
        contexts = []
        current_length = 0
        
        for i, result in enumerate(results, 1):
            # Calculate budget per result
            remaining = max_total_length - current_length
            per_result_budget = remaining // (len(results) - i + 1)
            
            if per_result_budget < 200:
                break
            
            context = self.build_full_context(
                result,
                max_context_length=per_result_budget
            )
            
            # Add separator between results
            if contexts:
                separator = f"\n{'='*50}\n"
                contexts.append(separator)
                current_length += len(separator)
            
            contexts.append(context)
            current_length += len(context)
        
        return "".join(contexts)
    
    def group_by_file(
        self, 
        results: List[SearchResult]
    ) -> Dict[str, List[SearchResult]]:
        """
        Group results by file for better organization.
        
        Args:
            results: Search results
            
        Returns:
            Dict mapping file paths to results
        """
        grouped: Dict[str, List[SearchResult]] = {}
        
        for result in results:
            file_path = result.file_path or "unknown"
            if file_path not in grouped:
                grouped[file_path] = []
            grouped[file_path].append(result)
        
        return grouped
    
    def deduplicate(
        self, 
        results: List[SearchResult]
    ) -> List[SearchResult]:
        """
        Remove duplicate results based on node_id.
        
        Args:
            results: Results potentially containing duplicates
            
        Returns:
            Deduplicated results (keeping highest score)
        """
        seen: Dict[str, SearchResult] = {}
        
        for result in results:
            if result.node_id not in seen:
                seen[result.node_id] = result
            elif result.score > seen[result.node_id].score:
                seen[result.node_id] = result
        
        # Sort by score
        deduped = list(seen.values())
        deduped.sort(key=lambda x: x.score, reverse=True)
        
        return deduped
