"""
Query Expander - Transforms vague queries into code-specific search terms.

Uses LLM and Codebase DNA to generate better search queries.
"""

from pathlib import Path
from typing import List, Optional, Dict, Any
import re

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import CodebaseDNA
from config import get_settings

try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


class QueryExpander:
    """
    Expands vague user queries into code-specific search terms.
    
    Features:
    - LLM-based semantic expansion
    - Codebase DNA context integration
    - Rule-based pattern matching (fallback)
    """
    
    EXPANSION_PROMPT = '''You are a code search expert helping developers find relevant code.

Given this user query: "{query}"

Codebase Context:
- Primary Language: {language}
- Frameworks: {frameworks}
- Architecture: {architecture}
- Key Entities: {entities}

Generate 3-5 search queries that would find relevant code. Focus on:
1. Function/class names that might handle this
2. Error types and exception handling
3. Module/file names in this tech stack
4. API endpoints or handlers
5. Database operations if relevant

Return ONLY a JSON array of strings, no explanation:
["query1", "query2", "query3"]'''

    # Common patterns for rule-based expansion
    ERROR_PATTERNS = {
        r'500|internal\s*server|server\s*error': [
            'InternalServerError', 'panic recover', 'error handling', 
            'try catch', 'exception handler', 'middleware error'
        ],
        r'404|not\s*found': [
            'NotFound', 'ResourceNotFound', '404 handler', 'route not found'
        ],
        r'401|unauthorized|auth': [
            'authentication', 'auth middleware', 'JWT', 'token validation',
            'unauthorized handler', 'login', 'session'
        ],
        r'timeout|slow|performance': [
            'timeout', 'context deadline', 'query optimization',
            'N+1', 'database connection', 'cache', 'async'
        ],
        r'null|nil|undefined': [
            'null pointer', 'nil check', 'optional', 'nullable',
            'default value', 'validation'
        ],
    }
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize query expander.
        
        Args:
            api_key: Google AI API key
        """
        settings = get_settings()
        self.model = None
        
        if GENAI_AVAILABLE:
            genai.configure(api_key=api_key or settings.gemini_api_key)
            self.model = genai.GenerativeModel(settings.llm_model)
    
    def expand(
        self, 
        query: str, 
        codebase_dna: Optional[CodebaseDNA] = None,
        max_expansions: int = 5
    ) -> List[str]:
        """
        Expand query into multiple search terms.
        
        Args:
            query: Original user query
            codebase_dna: Context about codebase structure
            max_expansions: Maximum number of expanded queries
            
        Returns:
            List of expanded queries (original + expansions)
        """
        expanded = [query]  # Always include original
        
        # Try LLM expansion first
        if self.model and codebase_dna:
            llm_expansions = self._expand_with_llm(query, codebase_dna)
            expanded.extend(llm_expansions[:max_expansions - 1])
        
        # Add rule-based expansions
        pattern_expansions = self._expand_with_patterns(query)
        for exp in pattern_expansions:
            if exp not in expanded and len(expanded) < max_expansions:
                expanded.append(exp)
        
        # Add DNA-based expansions
        if codebase_dna:
            dna_expansions = self._expand_with_dna(query, codebase_dna)
            for exp in dna_expansions:
                if exp not in expanded and len(expanded) < max_expansions:
                    expanded.append(exp)
        
        return expanded[:max_expansions]
    
    def _expand_with_llm(
        self, 
        query: str, 
        dna: CodebaseDNA
    ) -> List[str]:
        """Use LLM to expand query with codebase context."""
        if not self.model:
            return []
        
        try:
            # Build context from DNA
            language = max(dna.languages.items(), key=lambda x: x[1])[0] if dna.languages else "unknown"
            frameworks = ", ".join(dna.frameworks[:5]) if dna.frameworks else "none detected"
            entities = ", ".join([e.name for e in dna.core_entities[:10]]) if dna.core_entities else "none detected"
            
            prompt = self.EXPANSION_PROMPT.format(
                query=query,
                language=language,
                frameworks=frameworks,
                architecture=dna.architecture_type,
                entities=entities
            )
            
            response = self.model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    max_output_tokens=200,
                    temperature=0.3
                )
            )
            
            # Parse JSON response
            text = response.text.strip()
            # Extract JSON array
            match = re.search(r'\[.*\]', text, re.DOTALL)
            if match:
                import json
                expansions = json.loads(match.group())
                return [str(e) for e in expansions if isinstance(e, str)]
            
        except Exception as e:
            print(f"[QueryExpander] LLM expansion failed: {e}")
        
        return []
    
    def _expand_with_patterns(self, query: str) -> List[str]:
        """Rule-based expansion for common patterns."""
        expansions = []
        query_lower = query.lower()
        
        for pattern, terms in self.ERROR_PATTERNS.items():
            if re.search(pattern, query_lower):
                expansions.extend(terms[:3])  # Add up to 3 terms per pattern
        
        return expansions
    
    def _expand_with_dna(
        self, 
        query: str, 
        dna: CodebaseDNA
    ) -> List[str]:
        """Expand using Codebase DNA context."""
        expansions = []
        query_lower = query.lower()
        
        # Add relevant entities from DNA
        entity_names = [e.name for e in dna.core_entities] if dna.core_entities else []
        for entity in entity_names:
            entity_lower = entity.lower()
            # Check if query terms appear in entity name
            for term in query_lower.split():
                if len(term) > 3 and term in entity_lower:
                    expansions.append(entity)
                    break
        
        # Add framework-specific terms
        framework_terms = {
            'fiber': ['fiber.Ctx', 'c.JSON', 'fiber.Handler', 'fiber.Router'],
            'gin': ['gin.Context', 'c.JSON', 'gin.HandlerFunc'],
            'echo': ['echo.Context', 'c.JSON', 'echo.HandlerFunc'],
            'fastapi': ['FastAPI', 'Depends', 'HTTPException'],
            'express': ['req', 'res', 'next', 'middleware'],
            'django': ['views', 'models', 'serializers'],
        }
        
        for framework in dna.frameworks:
            framework_lower = framework.lower()
            for key, terms in framework_terms.items():
                if key in framework_lower:
                    expansions.extend(terms[:2])
        
        return expansions
    
    def expand_for_error(self, error_message: str) -> List[str]:
        """
        Special expansion for error messages.
        
        Args:
            error_message: Error text to expand
            
        Returns:
            Search queries targeting error handling code
        """
        expansions = [error_message]
        
        # Extract key terms from error
        # Remove common noise words
        noise_words = {'error', 'the', 'a', 'an', 'in', 'at', 'on', 'is', 'was'}
        terms = [
            t for t in re.findall(r'\b\w+\b', error_message.lower())
            if t not in noise_words and len(t) > 2
        ]
        
        # Add variations
        if terms:
            expansions.append(' '.join(terms[:5]))
            expansions.append(f"error handling {terms[0]}")
            expansions.append(f"exception {terms[0]}")
        
        return expansions
