"""
Query Decomposer - Breaks complex queries into simpler sub-queries.

Part of the Meta-RAG system for improving retrieval on complex questions.
"""

from pathlib import Path
from typing import List, Optional, Tuple
import re

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import get_settings

try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


# Patterns indicating complex queries that need decomposition
COMPLEXITY_PATTERNS = [
    r'\band\b.*\band\b',           # Multiple "and" conjunctions
    r'\bor\b.*\bor\b',             # Multiple "or" conjunctions  
    r'\bhow\b.*\bwhy\b',           # How + Why in same query
    r'\bwhat\b.*\bhow\b.*\bwhere\b',  # Multiple question words
    r',\s*\w+,\s*\w+',             # Multiple comma-separated items
    r'\b(first|then|after|before|finally)\b',  # Sequential steps
    r'\b(compare|difference|versus|vs)\b',     # Comparison queries
    r'\b(all|every|each)\b.*\b(and|with)\b',   # Comprehensive queries
]

# Simple query indicators (probably don't need decomposition)
SIMPLE_PATTERNS = [
    r'^what is \w+\??$',           # Simple "what is X"
    r'^where is \w+\??$',          # Simple "where is X"
    r'^who (calls|uses) \w+\??$',  # Simple caller query
    r'^\w+ (function|class|method)$',  # Just a name
]


class QueryDecomposer:
    """
    Decomposes complex queries into simpler sub-queries.
    
    Features:
    - LLM-based intelligent decomposition
    - Rule-based complexity detection
    - Sub-query result merging with RRF
    
    Example:
        decomposer = QueryDecomposer()
        
        # Check if complex
        if decomposer.is_complex("How does auth work and where is it configured?"):
            sub_queries = decomposer.decompose(query)
            # ["How does auth work?", "Where is auth configured?"]
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the decomposer.
        
        Args:
            api_key: Google AI API key (uses env if not provided)
        """
        self.settings = get_settings()
        self.api_key = api_key or self.settings.gemini_api_key
        self._model = None
        
        # Compile patterns
        self._complexity_patterns = [re.compile(p, re.IGNORECASE) for p in COMPLEXITY_PATTERNS]
        self._simple_patterns = [re.compile(p, re.IGNORECASE) for p in SIMPLE_PATTERNS]
        
        if GENAI_AVAILABLE and self.api_key:
            genai.configure(api_key=self.api_key)
            self._model = genai.GenerativeModel('gemini-2.0-flash-exp')
    
    def is_complex(self, query: str) -> bool:
        """
        Determine if query needs decomposition.
        
        Args:
            query: User query
            
        Returns:
            True if query is complex and should be decomposed
        """
        query = query.strip()
        
        # Check simple patterns first
        for pattern in self._simple_patterns:
            if pattern.match(query):
                return False
        
        # Check complexity patterns
        for pattern in self._complexity_patterns:
            if pattern.search(query):
                return True
        
        # Check length and word count
        words = query.split()
        if len(words) > 15:
            return True
        
        # Check for multiple question marks or statements
        if query.count('?') > 1:
            return True
        
        return False
    
    def decompose(
        self, 
        query: str, 
        max_subqueries: int = 5
    ) -> List[str]:
        """
        Break down a complex query into sub-queries.
        
        Args:
            query: Complex query to decompose
            max_subqueries: Maximum number of sub-queries to generate
            
        Returns:
            List of sub-queries (original included if not decomposable)
        """
        if not self.is_complex(query):
            return [query]
        
        if self._model:
            return self._decompose_with_llm(query, max_subqueries)
        else:
            return self._decompose_with_rules(query, max_subqueries)
    
    def _decompose_with_llm(
        self, 
        query: str, 
        max_subqueries: int
    ) -> List[str]:
        """Use LLM to intelligently decompose query."""
        prompt = f"""Break down this complex query into simpler, independent sub-queries.
Each sub-query should be:
- Self-contained and searchable
- Focused on ONE aspect of the original question
- Answerable independently

Original query: "{query}"

Return ONLY the sub-queries, one per line. Maximum {max_subqueries} sub-queries.
If the query cannot be meaningfully decomposed, return just the original query.

Sub-queries:"""

        try:
            response = self._model.generate_content(prompt)
            text = response.text.strip()
            
            # Parse sub-queries
            sub_queries = []
            for line in text.split('\n'):
                line = line.strip()
                # Remove numbering like "1.", "- ", etc.
                line = re.sub(r'^[\d\.\-\*\)\]]+\s*', '', line)
                if line and len(line) > 5:
                    sub_queries.append(line)
            
            if not sub_queries:
                return [query]
            
            return sub_queries[:max_subqueries]
            
        except Exception as e:
            print(f"[QueryDecomposer] LLM decomposition failed: {e}")
            return self._decompose_with_rules(query, max_subqueries)
    
    def _decompose_with_rules(
        self, 
        query: str, 
        max_subqueries: int
    ) -> List[str]:
        """Rule-based decomposition fallback."""
        sub_queries = []
        
        # Split on "and" conjunctions
        if ' and ' in query.lower():
            parts = re.split(r'\s+and\s+', query, flags=re.IGNORECASE)
            for part in parts:
                part = part.strip()
                if part and len(part) > 5:
                    # Add question word if missing
                    if not any(part.lower().startswith(w) for w in ['what', 'how', 'where', 'who', 'why', 'when']):
                        part = f"What is {part}?"
                    sub_queries.append(part)
        
        # Split on multiple questions
        elif query.count('?') > 1:
            parts = query.split('?')
            for part in parts:
                part = part.strip()
                if part and len(part) > 5:
                    sub_queries.append(part + '?')
        
        # Split on commas for list queries
        elif ',' in query:
            # Extract the subject
            match = re.match(r'(.+?)\s+(about|for|of|in)\s+(.+)', query, re.IGNORECASE)
            if match:
                prefix = match.group(1)
                prep = match.group(2)
                items = match.group(3).split(',')
                for item in items:
                    item = item.strip()
                    if item:
                        sub_queries.append(f"{prefix} {prep} {item}")
        
        if not sub_queries:
            return [query]
        
        return sub_queries[:max_subqueries]
    
    def merge_results(
        self,
        sub_results: List["RetrievalResult"],
        k: int = 60
    ) -> "RetrievalResult":
        """
        Merge results from sub-queries using Reciprocal Rank Fusion.
        
        Args:
            sub_results: List of RetrievalResult from each sub-query
            k: RRF constant (default 60)
            
        Returns:
            Merged RetrievalResult
        """
        from models import SearchResult, RetrievalResult, RetrievalStrategy
        import time
        
        if not sub_results:
            return RetrievalResult(
                results=[],
                strategy_used=RetrievalStrategy.HYBRID,
                query="",
                total_found=0,
                retrieval_time_ms=0
            )
        
        if len(sub_results) == 1:
            return sub_results[0]
        
        start = time.time()
        
        # RRF fusion
        scores = {}
        result_map = {}
        
        for result in sub_results:
            for rank, item in enumerate(result.results, 1):
                node_id = item.node_id
                rrf_score = 1.0 / (k + rank)
                
                if node_id in scores:
                    scores[node_id] += rrf_score
                else:
                    scores[node_id] = rrf_score
                    result_map[node_id] = item
        
        # Sort by RRF score
        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        
        # Build merged results
        merged = []
        for node_id in sorted_ids:
            item = result_map[node_id]
            # Update score with RRF score
            merged.append(SearchResult(
                node_id=item.node_id,
                content=item.content,
                score=scores[node_id],
                node_type=item.node_type,
                file_path=item.file_path,
                name=item.name,
                start_line=item.start_line,
                end_line=item.end_line,
                metadata={**item.metadata, "rrf_merged": True}
            ))
        
        # Combine original queries
        combined_query = " | ".join(r.query for r in sub_results if r.query)
        
        return RetrievalResult(
            results=merged,
            strategy_used=RetrievalStrategy.HYBRID,
            query=combined_query,
            total_found=len(merged),
            retrieval_time_ms=(time.time() - start) * 1000,
            metadata={"decomposed": True, "sub_query_count": len(sub_results)}
        )
