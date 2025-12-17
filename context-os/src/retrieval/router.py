"""
Two-phase query router for intelligent retrieval strategy selection.

Phase 1: Intent classification
Phase 2: Strategy selection
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import re

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import QueryIntent, RetrievalStrategy
from config import get_settings

try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


# Intent patterns for rule-based classification
INTENT_PATTERNS = {
    QueryIntent.UNDERSTAND: [
        r"what does .+ do",
        r"what is .+",
        r"how does .+ work",
        r"explain .+",
        r"describe .+",
        r"purpose of .+",
    ],
    QueryIntent.NAVIGATE: [
        r"who calls .+",
        r"where is .+ used",
        r"where is .+ defined",
        r"find .+ usage",
        r"show me .+ callers",
        r"what calls .+",
        r"dependencies of .+",
        r"what imports .+",
    ],
    QueryIntent.DEBUG: [
        r"why .+ (slow|error|fail|crash)",
        r"debug .+",
        r"trace .+",
        r"performance of .+",
        r"error in .+",
        r"fix .+",
        r"issue with .+",
    ],
    QueryIntent.REFACTOR: [
        r"how to (rename|refactor|move|extract) .+",
        r"rename .+",
        r"refactor .+",
        r"impact of changing .+",
        r"what would break if .+",
    ],
    QueryIntent.SECURITY: [
        r"security .+",
        r"vulnerability .+",
        r"sql injection",
        r"xss",
        r"authentication .+",
        r"authorization .+",
        r"sanitize .+",
        r"validate .+",
    ],
}

# Strategy mapping per intent
INTENT_STRATEGY_MAP: Dict[QueryIntent, Tuple[RetrievalStrategy, Optional[RetrievalStrategy]]] = {
    QueryIntent.UNDERSTAND: (RetrievalStrategy.VECTOR_SEARCH, None),
    QueryIntent.NAVIGATE: (RetrievalStrategy.GRAPH_TRAVERSAL, RetrievalStrategy.VECTOR_SEARCH),
    QueryIntent.DEBUG: (RetrievalStrategy.TRACE_ANALYSIS, RetrievalStrategy.GRAPH_TRAVERSAL),
    QueryIntent.REFACTOR: (RetrievalStrategy.GRAPH_TRAVERSAL, RetrievalStrategy.VECTOR_SEARCH),
    QueryIntent.SECURITY: (RetrievalStrategy.PATTERN_MATCH, RetrievalStrategy.VECTOR_SEARCH),
    QueryIntent.GENERAL: (RetrievalStrategy.HYBRID, None),
}


@dataclass
class RoutingResult:
    """Result of query routing."""
    query: str
    intent: QueryIntent
    primary_strategy: RetrievalStrategy
    secondary_strategy: Optional[RetrievalStrategy]
    confidence: float
    extracted_entities: Dict[str, str] = field(default_factory=dict)
    reasoning: str = ""


class QueryRouter:
    """
    Two-phase query router for intelligent retrieval.
    
    Phase 1: Classify query intent (UNDERSTAND, NAVIGATE, DEBUG, etc.)
    Phase 2: Select retrieval strategy based on intent
    """
    
    CLASSIFICATION_PROMPT = """Classify the following code-related query into one of these intents:
- UNDERSTAND: Questions about what code does, how it works
- NAVIGATE: Questions about code relationships, callers, dependencies
- DEBUG: Questions about errors, performance, tracing
- REFACTOR: Questions about changing, renaming, restructuring code
- SECURITY: Questions about vulnerabilities, authentication
- GENERAL: Other general questions

Query: "{query}"

Also extract any mentioned entity names (functions, classes, files).

Respond in this format:
INTENT: [intent]
ENTITIES: [comma-separated list of entity names]
REASONING: [brief explanation]"""

    def __init__(self, use_llm: bool = True, api_key: Optional[str] = None):
        """
        Initialize the router.
        
        Args:
            use_llm: Whether to use LLM for classification
            api_key: Google AI API key
        """
        self.use_llm = use_llm and GENAI_AVAILABLE
        self._compiled_patterns = self._compile_patterns()
        
        if self.use_llm:
            settings = get_settings()
            genai.configure(api_key=api_key or settings.gemini_api_key)
            self.model = genai.GenerativeModel(settings.llm_model)
    
    def _compile_patterns(self) -> Dict[QueryIntent, List[re.Pattern]]:
        """Compile regex patterns for rule-based matching."""
        compiled = {}
        for intent, patterns in INTENT_PATTERNS.items():
            compiled[intent] = [re.compile(p, re.IGNORECASE) for p in patterns]
        return compiled
    
    def _rule_based_classify(self, query: str) -> Tuple[QueryIntent, float]:
        """
        Classify query using rule-based pattern matching.
        
        Returns:
            Tuple of (intent, confidence)
        """
        query_lower = query.lower()
        
        for intent, patterns in self._compiled_patterns.items():
            for pattern in patterns:
                if pattern.search(query_lower):
                    return intent, 0.8
        
        return QueryIntent.GENERAL, 0.5
    
    def _llm_classify(self, query: str) -> Tuple[QueryIntent, float, Dict[str, str], str]:
        """
        Classify query using LLM.
        
        Returns:
            Tuple of (intent, confidence, entities, reasoning)
        """
        prompt = self.CLASSIFICATION_PROMPT.format(query=query)
        
        try:
            response = self.model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    max_output_tokens=200,
                    temperature=0.1
                )
            )
            
            text = response.text.strip()
            
            # Parse response
            intent = QueryIntent.GENERAL
            entities = {}
            reasoning = ""
            
            for line in text.split('\n'):
                if line.startswith('INTENT:'):
                    intent_str = line.replace('INTENT:', '').strip().upper()
                    try:
                        intent = QueryIntent[intent_str]
                    except KeyError:
                        intent = QueryIntent.GENERAL
                        
                elif line.startswith('ENTITIES:'):
                    entities_str = line.replace('ENTITIES:', '').strip()
                    if entities_str and entities_str.lower() != 'none':
                        for entity in entities_str.split(','):
                            entity = entity.strip()
                            if entity:
                                entities[entity] = "entity"
                                
                elif line.startswith('REASONING:'):
                    reasoning = line.replace('REASONING:', '').strip()
            
            return intent, 0.9, entities, reasoning
            
        except Exception as e:
            # Fallback to rule-based
            intent, confidence = self._rule_based_classify(query)
            return intent, confidence, {}, str(e)
    
    def _extract_entities_rule_based(self, query: str) -> Dict[str, str]:
        """Extract entity names from query using rules."""
        entities = {}
        
        # Extract quoted strings
        quoted = re.findall(r'["\']([^"\']+)["\']', query)
        for q in quoted:
            entities[q] = "quoted"
        
        # Extract function-like patterns
        functions = re.findall(r'`([^`]+)`', query)
        for f in functions:
            entities[f] = "code"
        
        # Extract CamelCase or snake_case identifiers
        identifiers = re.findall(r'\b([A-Z][a-z]+[A-Z]\w*|[a-z]+_[a-z_]+)\b', query)
        for i in identifiers:
            if i not in ('CamelCase', 'snake_case'):
                entities[i] = "identifier"
        
        return entities
    
    def route(self, query: str) -> RoutingResult:
        """
        Route a query to appropriate retrieval strategy.
        
        Args:
            query: User query string
            
        Returns:
            RoutingResult with strategy selection
        """
        # Phase 1: Intent Classification
        if self.use_llm:
            intent, confidence, entities, reasoning = self._llm_classify(query)
            if not entities:
                entities = self._extract_entities_rule_based(query)
        else:
            intent, confidence = self._rule_based_classify(query)
            entities = self._extract_entities_rule_based(query)
            reasoning = f"Rule-based match for {intent.value}"
        
        # Phase 2: Strategy Selection
        primary, secondary = INTENT_STRATEGY_MAP.get(
            intent, 
            (RetrievalStrategy.HYBRID, None)
        )
        
        return RoutingResult(
            query=query,
            intent=intent,
            primary_strategy=primary,
            secondary_strategy=secondary,
            confidence=confidence,
            extracted_entities=entities,
            reasoning=reasoning
        )
    
    def get_strategy_context(self, result: RoutingResult) -> Dict[str, any]:
        """
        Get context for executing the selected strategy.
        
        Returns:
            Dict with strategy-specific parameters
        """
        context = {
            "query": result.query,
            "entities": list(result.extracted_entities.keys()),
        }
        
        if result.primary_strategy == RetrievalStrategy.VECTOR_SEARCH:
            context["search_type"] = "semantic"
            context["limit"] = 10
            
        elif result.primary_strategy == RetrievalStrategy.GRAPH_TRAVERSAL:
            context["search_type"] = "graph"
            context["traversal_depth"] = 3
            context["start_nodes"] = list(result.extracted_entities.keys())
            
        elif result.primary_strategy == RetrievalStrategy.TRACE_ANALYSIS:
            context["search_type"] = "trace"
            context["include_performance"] = True
            context["include_errors"] = True
            
        elif result.primary_strategy == RetrievalStrategy.PATTERN_MATCH:
            context["search_type"] = "pattern"
            context["security_focus"] = True
            
        else:  # HYBRID
            context["search_type"] = "hybrid"
            context["vector_weight"] = 0.6
            context["graph_weight"] = 0.4
        
        return context
