"""
Reflection Agent - Self-reflection for Meta-RAG iterative loop.

Evaluates retrieval results and decides whether to:
- Answer (sufficient confidence)
- Refine query and retry
- Expand search scope
- Decompose into sub-queries
"""

from pathlib import Path
from typing import List, Optional, Tuple, Any
from enum import Enum
from dataclasses import dataclass
import re

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import ConfidenceScore, RetrievalResult, SearchResult
from config import get_settings

try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


class ReflectionAction(Enum):
    """Action to take after reflection."""
    ANSWER = "answer"           # Results are sufficient, proceed to answer
    REFINE_QUERY = "refine"     # Refine the query and retry
    EXPAND_SEARCH = "expand"    # Broaden search with expanded keywords
    DECOMPOSE = "decompose"     # Break into sub-queries and search each
    GIVE_UP = "give_up"         # Max attempts reached, use best results


@dataclass
class ReflectionResult:
    """Result of reflection analysis."""
    action: ReflectionAction
    reasoning: str
    refined_query: Optional[str] = None
    suggestions: List[str] = None
    
    def __post_init__(self):
        if self.suggestions is None:
            self.suggestions = []


class ReflectionAgent:
    """
    Self-reflection agent for Meta-RAG loop.
    
    Evaluates retrieval results and confidence scores to decide
    the optimal next action for improving retrieval quality.
    
    Example:
        agent = ReflectionAgent()
        
        # After retrieval
        result = agent.reflect(
            query="How does auth work?",
            results=retrieval_result,
            confidence=confidence_score,
            attempt=1
        )
        
        if result.action == ReflectionAction.REFINE_QUERY:
            new_query = result.refined_query
            # Retry with new query
    """
    
    # Thresholds
    HIGH_CONFIDENCE = 0.75
    LOW_CONFIDENCE = 0.4
    MAX_ATTEMPTS = 3
    
    def __init__(
        self, 
        api_key: Optional[str] = None,
        max_attempts: int = 3,
        confidence_threshold: float = 0.7
    ):
        """
        Initialize reflection agent.
        
        Args:
            api_key: Google AI API key
            max_attempts: Maximum retry attempts
            confidence_threshold: Threshold for accepting results
        """
        self.settings = get_settings()
        self.api_key = api_key or self.settings.gemini_api_key
        self._model = None
        self.max_attempts = max_attempts
        self.confidence_threshold = confidence_threshold
        
        if GENAI_AVAILABLE and self.api_key:
            genai.configure(api_key=self.api_key)
            self._model = genai.GenerativeModel('gemini-2.0-flash-exp')
    
    def reflect(
        self,
        query: str,
        results: RetrievalResult,
        confidence: ConfidenceScore,
        attempt: int = 1
    ) -> ReflectionResult:
        """
        Evaluate results and decide next action.
        
        Args:
            query: Original search query
            results: Retrieval results
            confidence: Confidence score for the results
            attempt: Current attempt number (1-based)
            
        Returns:
            ReflectionResult with action and optional refined query
        """
        # Check max attempts
        if attempt >= self.max_attempts:
            return ReflectionResult(
                action=ReflectionAction.GIVE_UP,
                reasoning=f"Maximum attempts ({self.max_attempts}) reached"
            )
        
        # High confidence - we're done
        if confidence.overall >= self.confidence_threshold:
            return ReflectionResult(
                action=ReflectionAction.ANSWER,
                reasoning=f"High confidence ({confidence.overall:.2f}) - results are sufficient"
            )
        
        # No results at all
        if not results.results:
            return self._handle_no_results(query, attempt)
        
        # Low confidence - need to improve
        if confidence.overall < self.LOW_CONFIDENCE:
            return self._handle_low_confidence(query, results, confidence, attempt)
        
        # Medium confidence - try refinement
        return self._handle_medium_confidence(query, results, confidence, attempt)
    
    def _handle_no_results(
        self, 
        query: str, 
        attempt: int
    ) -> ReflectionResult:
        """Handle case with no results."""
        if attempt == 1:
            # First attempt - try expanding
            return ReflectionResult(
                action=ReflectionAction.EXPAND_SEARCH,
                reasoning="No results found. Expanding search with broader terms.",
                suggestions=self._generate_expansion_suggestions(query)
            )
        else:
            # Already tried expanding - try decomposition
            return ReflectionResult(
                action=ReflectionAction.DECOMPOSE,
                reasoning="Expansion didn't help. Trying query decomposition."
            )
    
    def _handle_low_confidence(
        self,
        query: str,
        results: RetrievalResult,
        confidence: ConfidenceScore,
        attempt: int
    ) -> ReflectionResult:
        """Handle low confidence results."""
        # Analyze why confidence is low
        analysis = self._analyze_low_confidence(query, results, confidence)
        
        if "specificity" in analysis.lower():
            # Query too vague - refine
            refined = self._refine_query(query, results, "more specific")
            return ReflectionResult(
                action=ReflectionAction.REFINE_QUERY,
                reasoning=analysis,
                refined_query=refined
            )
        elif "coverage" in analysis.lower():
            # Need more results - expand
            return ReflectionResult(
                action=ReflectionAction.EXPAND_SEARCH,
                reasoning=analysis,
                suggestions=self._generate_expansion_suggestions(query)
            )
        else:
            # Try decomposition as last resort
            return ReflectionResult(
                action=ReflectionAction.DECOMPOSE,
                reasoning=analysis
            )
    
    def _handle_medium_confidence(
        self,
        query: str,
        results: RetrievalResult,
        confidence: ConfidenceScore,
        attempt: int
    ) -> ReflectionResult:
        """Handle medium confidence - try to improve."""
        # Check what's missing
        if confidence.components.get("relevance", 1.0) < 0.6:
            # Results not relevant enough - refine query
            refined = self._refine_query(query, results, "more relevant terms")
            return ReflectionResult(
                action=ReflectionAction.REFINE_QUERY,
                reasoning=f"Results not highly relevant. Refining query.",
                refined_query=refined
            )
        
        if confidence.components.get("coverage", 1.0) < 0.5:
            # Incomplete coverage - expand
            return ReflectionResult(
                action=ReflectionAction.EXPAND_SEARCH,
                reasoning="Incomplete coverage. Expanding search.",
                suggestions=self._generate_expansion_suggestions(query)
            )
        
        # Default: accept current results
        return ReflectionResult(
            action=ReflectionAction.ANSWER,
            reasoning=f"Medium confidence ({confidence.overall:.2f}) - acceptable results"
        )
    
    def _analyze_low_confidence(
        self,
        query: str,
        results: RetrievalResult,
        confidence: ConfidenceScore
    ) -> str:
        """Analyze why confidence is low."""
        issues = []
        
        if confidence.components.get("specificity", 1.0) < 0.5:
            issues.append("Query lacks specificity")
        
        if confidence.components.get("relevance", 1.0) < 0.5:
            issues.append("Results not relevant to query")
        
        if confidence.components.get("coverage", 1.0) < 0.5:
            issues.append("Incomplete coverage of topic")
        
        if confidence.components.get("consistency", 1.0) < 0.5:
            issues.append("Inconsistent results")
        
        if not issues:
            issues.append("Overall low confidence")
        
        return ". ".join(issues) + "."
    
    def _refine_query(
        self,
        original_query: str,
        results: RetrievalResult,
        direction: str
    ) -> str:
        """
        Refine query based on results and direction.
        
        Args:
            original_query: Original search query
            results: Current results  
            direction: Refinement direction (e.g., "more specific")
            
        Returns:
            Refined query string
        """
        if self._model:
            return self._refine_with_llm(original_query, results, direction)
        else:
            return self._refine_with_rules(original_query, results, direction)
    
    def _refine_with_llm(
        self,
        query: str,
        results: RetrievalResult,
        direction: str
    ) -> str:
        """Use LLM to refine query."""
        # Get sample result names
        result_names = [r.name for r in results.results[:5]]
        
        prompt = f"""Refine this code search query to be {direction}.

Original query: "{query}"
Current results include: {', '.join(result_names) if result_names else 'nothing relevant'}

Generate a single improved query that will find more relevant code.
Only output the refined query, nothing else."""

        try:
            response = self._model.generate_content(prompt)
            refined = response.text.strip()
            # Clean up
            refined = refined.strip('"\'')
            if refined:
                return refined
        except Exception as e:
            print(f"[ReflectionAgent] LLM refinement failed: {e}")
        
        return self._refine_with_rules(query, results, direction)
    
    def _refine_with_rules(
        self,
        query: str,
        results: RetrievalResult,
        direction: str
    ) -> str:
        """Rule-based query refinement."""
        # Extract keywords from results
        if results.results:
            # Add most common words from result names
            names = [r.name for r in results.results[:5]]
            keywords = set()
            for name in names:
                # Split camelCase and snake_case
                parts = re.split(r'[_\s]|(?=[A-Z])', name)
                keywords.update(p.lower() for p in parts if len(p) > 2)
            
            # Add top keywords to query
            if keywords:
                top_kws = list(keywords)[:3]
                return f"{query} {' '.join(top_kws)}"
        
        # Add code-related terms if missing
        code_terms = ['function', 'class', 'method', 'implementation']
        for term in code_terms:
            if term not in query.lower():
                return f"{query} {term}"
        
        return query
    
    def _generate_expansion_suggestions(self, query: str) -> List[str]:
        """Generate keyword expansion suggestions."""
        suggestions = []
        
        # Synonym expansions
        synonyms = {
            'auth': ['authentication', 'login', 'authorize'],
            'user': ['account', 'profile', 'member'],
            'api': ['endpoint', 'route', 'handler'],
            'db': ['database', 'storage', 'repository'],
            'test': ['unittest', 'pytest', 'spec'],
        }
        
        query_lower = query.lower()
        for key, values in synonyms.items():
            if key in query_lower:
                suggestions.extend(values)
        
        # Add related code terms
        suggestions.extend(['implementation', 'handler', 'service'])
        
        return list(set(suggestions))[:5]
    
    def should_continue(
        self,
        confidence: ConfidenceScore,
        attempt: int
    ) -> bool:
        """
        Quick check if iteration should continue.
        
        Args:
            confidence: Current confidence score
            attempt: Current attempt number
            
        Returns:
            True if should retry, False if should stop
        """
        if attempt >= self.max_attempts:
            return False
        
        if confidence.overall >= self.confidence_threshold:
            return False
        
        return True
