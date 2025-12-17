"""
Uncertainty Detector - Confidence scoring and clarification generation.

Detects low-confidence situations and suggests clarifying questions.
"""

from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
import re
from collections import Counter

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import ConfidenceScore, SearchResult, RetrievalResult
from config import get_settings

try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


# Confidence factor weights
CONFIDENCE_WEIGHTS = {
    "retrieval_relevance": 0.30,   # Avg similarity score
    "result_consistency": 0.20,    # Agreement between results
    "query_specificity": 0.20,     # How specific is the query
    "coverage": 0.15,              # % of codebase relevant
    "recency": 0.15,               # How fresh is indexed data
}

# Query specificity indicators
SPECIFIC_INDICATORS = [
    r'`[^`]+`',                    # Code references in backticks
    r'function\s+\w+',             # Specific function mentions
    r'class\s+\w+',                # Specific class mentions
    r'\b[A-Z][a-z]+[A-Z]\w*\b',    # CamelCase identifiers
    r'\b\w+_\w+\b',                # snake_case identifiers
    r'line\s+\d+',                 # Line number references
    r'file\s+[\w/\\]+\.\w+',       # File path references
]

VAGUE_INDICATORS = [
    r'\bhow to\b',                 # General how-to
    r'\bwhat is\b',                # General what-is
    r'\bsomething\b',              # Vague reference
    r'\banything\b',               # Vague reference
    r'\bsomewhere\b',              # Vague location
    r'\bmaybe\b',                  # Uncertainty
    r'\bprobably\b',               # Uncertainty
]


@dataclass
class UncertaintyAnalysis:
    """Complete uncertainty analysis result."""
    confidence: ConfidenceScore
    should_clarify: bool
    clarification_questions: List[str]
    proceed_recommendation: str  # "proceed", "clarify", "warn"
    factors: Dict[str, float]


class UncertaintyDetector:
    """
    Detects uncertainty and suggests clarifications.
    
    Analyzes:
    - Query clarity and specificity
    - Retrieval result quality
    - Result consistency
    - Coverage and recency
    """
    
    CLARIFICATION_PROMPT = """Given the following ambiguous query and search results, generate 2-3 clarifying questions to better understand what the user needs.

Query: {query}

Search result types found:
{result_types}

Low confidence factors:
{low_factors}

Generate clarifying questions (one per line, no numbers):"""

    def __init__(self, api_key: Optional[str] = None):
        """Initialize the detector."""
        settings = get_settings()
        self.high_threshold = settings.high_confidence_threshold
        self.low_threshold = settings.low_confidence_threshold
        
        if GENAI_AVAILABLE:
            genai.configure(api_key=api_key or settings.gemini_api_key)
            self.model = genai.GenerativeModel(settings.llm_model)
        else:
            self.model = None
    
    def _score_query_specificity(self, query: str) -> float:
        """
        Score query specificity based on indicators.
        
        Returns:
            Float between 0 (vague) and 1 (specific)
        """
        specific_count = 0
        vague_count = 0
        
        for pattern in SPECIFIC_INDICATORS:
            if re.search(pattern, query, re.IGNORECASE):
                specific_count += 1
        
        for pattern in VAGUE_INDICATORS:
            if re.search(pattern, query, re.IGNORECASE):
                vague_count += 1
        
        # Calculate score
        if specific_count + vague_count == 0:
            return 0.5  # Neutral
        
        score = (specific_count - vague_count * 0.5) / max(len(SPECIFIC_INDICATORS), 1)
        return max(0, min(1, 0.5 + score))
    
    def _score_retrieval_relevance(self, results: List[SearchResult]) -> float:
        """
        Score relevance based on search result scores.
        
        Returns:
            Average relevance score
        """
        if not results:
            return 0.0
        
        # Use top-k results
        top_k = results[:5]
        avg_score = sum(r.score for r in top_k) / len(top_k)
        
        return avg_score
    
    def _score_result_consistency(self, results: List[SearchResult]) -> float:
        """
        Score consistency of results (do they agree?).
        
        Returns:
            Consistency score
        """
        if len(results) < 2:
            return 0.5  # Not enough to judge
        
        # Check if results are from same files/areas
        files = [r.file_path for r in results[:10]]
        file_counts = Counter(files)
        
        # Higher consistency if results cluster in fewer files
        unique_ratio = len(file_counts) / len(files)
        
        # Check node type consistency
        types = [r.node_type for r in results[:10]]
        type_counts = Counter(types)
        type_consistency = type_counts.most_common(1)[0][1] / len(types)
        
        return (1 - unique_ratio) * 0.5 + type_consistency * 0.5
    
    def _score_coverage(self, results: List[SearchResult], total_nodes: int = 1000) -> float:
        """
        Score how well the results cover the query.
        
        Returns:
            Coverage score
        """
        if not results:
            return 0.0
        
        # Simple heuristic: more results = better coverage
        result_count = len(results)
        
        # Diminishing returns after 10 results
        coverage = min(result_count / 10, 1.0)
        
        return coverage
    
    def _score_recency(self, metadata: Optional[Dict] = None) -> float:
        """
        Score data recency.
        
        Returns:
            Recency score (1.0 for fresh data)
        """
        # In a real implementation, this would check index timestamps
        # For now, assume fresh data
        return 0.9
    
    def score_query(self, query: str) -> ConfidenceScore:
        """
        Score confidence for a query before retrieval.
        
        Args:
            query: User query
            
        Returns:
            ConfidenceScore
        """
        specificity = self._score_query_specificity(query)
        
        components = {
            "query_specificity": specificity,
        }
        
        reasoning = []
        suggestions = []
        
        if specificity < 0.4:
            reasoning.append("Query is quite vague")
            suggestions.append("Can you specify which function/class you're asking about?")
        elif specificity < 0.6:
            reasoning.append("Query could be more specific")
            suggestions.append("Consider providing the filename or function name")
        else:
            reasoning.append("Query is reasonably specific")
        
        return ConfidenceScore(
            overall=specificity,
            components=components,
            reasoning=". ".join(reasoning),
            suggestions=suggestions
        )
    
    def score_retrieval(
        self,
        query: str,
        retrieval_result: RetrievalResult,
        total_nodes: int = 1000
    ) -> ConfidenceScore:
        """
        Score confidence after retrieval.
        
        Args:
            query: Original query
            retrieval_result: Results from retrieval
            total_nodes: Total indexed nodes
            
        Returns:
            ConfidenceScore
        """
        results = retrieval_result.results
        
        # Calculate all factors
        factors = {
            "retrieval_relevance": self._score_retrieval_relevance(results),
            "result_consistency": self._score_result_consistency(results),
            "query_specificity": self._score_query_specificity(query),
            "coverage": self._score_coverage(results, total_nodes),
            "recency": self._score_recency(),
        }
        
        # Calculate weighted overall score
        overall = sum(
            factors[k] * CONFIDENCE_WEIGHTS[k]
            for k in factors
        )
        
        # Generate reasoning
        reasoning_parts = []
        suggestions = []
        
        low_factors = [k for k, v in factors.items() if v < 0.5]
        
        if factors["retrieval_relevance"] < 0.5:
            reasoning_parts.append("Search results have low relevance scores")
            suggestions.append("Try rephrasing your question with different keywords")
        
        if factors["result_consistency"] < 0.4:
            reasoning_parts.append("Search results are inconsistent")
            suggestions.append("The codebase may have multiple relevant areas - can you narrow down?")
        
        if factors["query_specificity"] < 0.4:
            reasoning_parts.append("Query is too vague")
            suggestions.append("Please specify the exact function, class, or file you're asking about")
        
        if factors["coverage"] < 0.3:
            reasoning_parts.append("Few results found")
            suggestions.append("Try broadening your search or checking spelling")
        
        if not reasoning_parts:
            reasoning_parts.append("Results look reasonable")
        
        return ConfidenceScore(
            overall=overall,
            components=factors,
            reasoning=". ".join(reasoning_parts),
            suggestions=suggestions
        )
    
    def generate_clarifications(
        self,
        query: str,
        confidence: ConfidenceScore,
        results: Optional[List[SearchResult]] = None
    ) -> List[str]:
        """
        Generate clarifying questions using LLM.
        
        Args:
            query: Original query
            confidence: Confidence score
            results: Optional search results
            
        Returns:
            List of clarifying questions
        """
        # First, use rule-based clarifications from confidence
        clarifications = list(confidence.suggestions)
        
        # If we have LLM, generate more specific questions
        if self.model and confidence.overall < self.high_threshold:
            try:
                # Format result types
                result_types = "None found"
                if results:
                    types = Counter(r.node_type.value for r in results[:10])
                    result_types = ", ".join(f"{v} {k}(s)" for k, v in types.most_common())
                
                # Format low factors
                low_factors = [
                    f"{k}: {v:.2f}"
                    for k, v in confidence.components.items()
                    if v < 0.5
                ]
                
                prompt = self.CLARIFICATION_PROMPT.format(
                    query=query,
                    result_types=result_types,
                    low_factors=", ".join(low_factors) if low_factors else "None"
                )
                
                response = self.model.generate_content(
                    prompt,
                    generation_config=genai.GenerationConfig(
                        max_output_tokens=150,
                        temperature=0.7
                    )
                )
                
                # Parse questions
                for line in response.text.strip().split('\n'):
                    line = line.strip()
                    if line and line.endswith('?'):
                        # Remove leading numbers/bullets
                        line = re.sub(r'^[\d\.\-\*]+\s*', '', line)
                        if line not in clarifications:
                            clarifications.append(line)
                
            except Exception:
                pass
        
        return clarifications[:5]  # Limit to 5 questions
    
    def analyze(
        self,
        query: str,
        retrieval_result: Optional[RetrievalResult] = None,
        total_nodes: int = 1000
    ) -> UncertaintyAnalysis:
        """
        Perform complete uncertainty analysis.
        
        Args:
            query: User query
            retrieval_result: Optional retrieval results
            total_nodes: Total indexed nodes
            
        Returns:
            UncertaintyAnalysis with recommendations
        """
        # Score confidence
        if retrieval_result:
            confidence = self.score_retrieval(query, retrieval_result, total_nodes)
        else:
            confidence = self.score_query(query)
        
        # Determine if clarification is needed
        should_clarify = confidence.overall < self.low_threshold
        
        # Generate clarification questions if needed
        clarifications = []
        if confidence.overall < self.high_threshold:
            results = retrieval_result.results if retrieval_result else None
            clarifications = self.generate_clarifications(query, confidence, results)
        
        # Determine recommendation
        if confidence.overall >= self.high_threshold:
            recommendation = "proceed"
        elif confidence.overall >= self.low_threshold:
            recommendation = "warn"
        else:
            recommendation = "clarify"
        
        return UncertaintyAnalysis(
            confidence=confidence,
            should_clarify=should_clarify,
            clarification_questions=clarifications,
            proceed_recommendation=recommendation,
            factors=confidence.components
        )
    
    def format_uncertainty_message(self, analysis: UncertaintyAnalysis) -> str:
        """
        Format uncertainty analysis for user display.
        
        Args:
            analysis: Uncertainty analysis result
            
        Returns:
            Formatted message string
        """
        confidence_pct = analysis.confidence.overall * 100
        
        parts = [f"Confidence: {confidence_pct:.0f}%"]
        
        if analysis.proceed_recommendation == "clarify":
            parts.append("\n⚠️ I'm not confident I understand your question correctly.")
            parts.append("\nBefore I answer, could you clarify:")
            for i, q in enumerate(analysis.clarification_questions, 1):
                parts.append(f"\n{i}. {q}")
                
        elif analysis.proceed_recommendation == "warn":
            parts.append("\nℹ️ I'll answer, but my confidence is moderate.")
            parts.append(f"\nReason: {analysis.confidence.reasoning}")
            if analysis.clarification_questions:
                parts.append("\nYou might also clarify:")
                parts.append(f"- {analysis.clarification_questions[0]}")
        
        return "".join(parts)
