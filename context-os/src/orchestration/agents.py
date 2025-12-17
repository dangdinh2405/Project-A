"""
Multi-Agent Orchestrator for Context OS.

Coordinates specialized agents for complex code understanding tasks.
"""

from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import QueryIntent, RetrievalResult, SearchResult
from config import get_settings

try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


class AgentRole(Enum):
    """Roles for specialized agents."""
    PLANNER = "planner"
    SEARCHER = "searcher"
    ANALYZER = "analyzer"
    CODER = "coder"
    REVIEWER = "reviewer"


@dataclass
class AgentMessage:
    """Message passed between agents."""
    from_agent: AgentRole
    to_agent: AgentRole
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResult:
    """Result from an agent's work."""
    agent: AgentRole
    success: bool
    output: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    next_agent: Optional[AgentRole] = None


class BaseAgent(ABC):
    """Base class for all agents."""
    
    def __init__(self, role: AgentRole, model: Optional[Any] = None):
        self.role = role
        self.model = model
    
    @abstractmethod
    def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        """Execute the agent's task."""
        pass
    
    def _generate(self, prompt: str, max_tokens: int = 500) -> str:
        """Generate response using LLM."""
        if not self.model:
            return "LLM not available"
        
        try:
            response = self.model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    max_output_tokens=max_tokens,
                    temperature=0.3
                )
            )
            return response.text.strip()
        except Exception as e:
            return f"Error: {str(e)}"


class PlannerAgent(BaseAgent):
    """
    Planner Agent - Decomposes complex queries into subtasks.
    """
    
    PLANNING_PROMPT = """Analyze this code-related query and break it down into steps.

Query: {query}

Context type: {intent}

Break this down into 2-4 specific subtasks. For each subtask, specify:
1. What to search for or analyze
2. What information to extract

Format as numbered steps."""

    def __init__(self, model: Optional[Any] = None):
        super().__init__(AgentRole.PLANNER, model)
    
    def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        query = input_data.get("query", "")
        intent = input_data.get("intent", QueryIntent.GENERAL)
        
        prompt = self.PLANNING_PROMPT.format(
            query=query,
            intent=intent.value
        )
        
        plan = self._generate(prompt)
        
        return AgentResult(
            agent=self.role,
            success=True,
            output=plan,
            metadata={"query": query, "intent": intent.value},
            next_agent=AgentRole.SEARCHER
        )


class SearcherAgent(BaseAgent):
    """
    Searcher Agent - Executes search strategies.
    """
    
    def __init__(self, retriever: Optional[Any] = None, model: Optional[Any] = None):
        super().__init__(AgentRole.SEARCHER, model)
        self.retriever = retriever
    
    def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        query = input_data.get("query", "")
        entities = input_data.get("entities", [])
        
        if not self.retriever:
            return AgentResult(
                agent=self.role,
                success=False,
                output="No retriever available",
                next_agent=None
            )
        
        # Perform hybrid search
        result = self.retriever.hybrid_search(query, entities)
        
        return AgentResult(
            agent=self.role,
            success=True,
            output=f"Found {len(result.results)} relevant results",
            metadata={
                "results": result.results,
                "retrieval_time_ms": result.retrieval_time_ms
            },
            next_agent=AgentRole.ANALYZER
        )


class AnalyzerAgent(BaseAgent):
    """
    Analyzer Agent - Synthesizes search results into insights.
    """
    
    ANALYSIS_PROMPT = """Analyze these code search results to answer the query.

Query: {query}

Search Results:
{results}

Provide a clear, accurate analysis based only on the code shown.
If the results don't fully answer the query, say what's missing."""

    def __init__(self, model: Optional[Any] = None):
        super().__init__(AgentRole.ANALYZER, model)
    
    def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        query = input_data.get("query", "")
        results = input_data.get("results", [])
        
        # Format results for analysis - use more results for comprehensive view
        results_text = "\n\n".join([
            f"**{r.name}** ({r.file_path}:{r.start_line})\n```\n{r.content[:1000]}\n```"
            for r in results[:50]  # Use up to 50 results
        ])
        
        prompt = self.ANALYSIS_PROMPT.format(
            query=query,
            results=results_text if results_text else "No results found"
        )
        
        analysis = self._generate(prompt, max_tokens=1200)  # Increased from 800
        
        return AgentResult(
            agent=self.role,
            success=True,
            output=analysis,
            metadata={"result_count": len(results)},
            next_agent=None  # End of chain for simple queries
        )


class CoderAgent(BaseAgent):
    """
    Coder Agent - Generates or modifies code.
    """
    
    CODING_PROMPT = """Based on the analysis, generate or modify code as needed.

Request: {request}

Context:
{context}

Generate clean, well-documented code."""

    def __init__(self, model: Optional[Any] = None):
        super().__init__(AgentRole.CODER, model)
    
    def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        request = input_data.get("request", "")
        context = input_data.get("context", "")
        
        prompt = self.CODING_PROMPT.format(
            request=request,
            context=context[:2000]
        )
        
        code = self._generate(prompt, max_tokens=1000)
        
        return AgentResult(
            agent=self.role,
            success=True,
            output=code,
            next_agent=AgentRole.REVIEWER
        )


class ReviewerAgent(BaseAgent):
    """
    Reviewer Agent - Reviews code for quality and correctness.
    """
    
    REVIEW_PROMPT = """Review this code for:
1. Correctness
2. Style and best practices
3. Potential issues

Code:
```
{code}
```

Provide a brief review with any suggested improvements."""

    def __init__(self, model: Optional[Any] = None):
        super().__init__(AgentRole.REVIEWER, model)
    
    def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        code = input_data.get("code", "")
        
        prompt = self.REVIEW_PROMPT.format(code=code[:2000])
        
        review = self._generate(prompt, max_tokens=500)
        
        return AgentResult(
            agent=self.role,
            success=True,
            output=review,
            next_agent=None
        )


class AgentOrchestrator:
    """
    Orchestrates multiple agents to handle complex queries.
    
    Manages agent lifecycle, message passing, and result aggregation.
    """
    
    def __init__(
        self,
        retriever: Optional[Any] = None,
        api_key: Optional[str] = None
    ):
        """
        Initialize the orchestrator.
        
        Args:
            retriever: HybridRetriever instance
            api_key: Google AI API key
        """
        settings = get_settings()
        
        self.model = None
        if GENAI_AVAILABLE:
            genai.configure(api_key=api_key or settings.gemini_api_key)
            self.model = genai.GenerativeModel(settings.llm_model)
        
        # Initialize agents
        self.agents: Dict[AgentRole, BaseAgent] = {
            AgentRole.PLANNER: PlannerAgent(self.model),
            AgentRole.SEARCHER: SearcherAgent(retriever, self.model),
            AgentRole.ANALYZER: AnalyzerAgent(self.model),
            AgentRole.CODER: CoderAgent(self.model),
            AgentRole.REVIEWER: ReviewerAgent(self.model),
        }
        
        self.message_history: List[AgentMessage] = []
        self.results: List[AgentResult] = []
    
    def _select_start_agent(self, intent: QueryIntent) -> AgentRole:
        """Select starting agent based on intent."""
        intent_to_agent = {
            QueryIntent.UNDERSTAND: AgentRole.SEARCHER,
            QueryIntent.NAVIGATE: AgentRole.SEARCHER,
            QueryIntent.DEBUG: AgentRole.PLANNER,
            QueryIntent.REFACTOR: AgentRole.PLANNER,
            QueryIntent.SECURITY: AgentRole.SEARCHER,
            QueryIntent.GENERAL: AgentRole.SEARCHER,
        }
        return intent_to_agent.get(intent, AgentRole.SEARCHER)
    
    def execute(
        self,
        query: str,
        intent: QueryIntent,
        entities: Optional[List[str]] = None,
        max_steps: int = 5
    ) -> Dict[str, Any]:
        """
        Execute agent pipeline for a query.
        
        Args:
            query: User query
            intent: Classified intent
            entities: Extracted entity names
            max_steps: Maximum agent steps
            
        Returns:
            Dict with final answer and execution trace
        """
        self.results = []
        
        # Prepare input
        current_input = {
            "query": query,
            "intent": intent,
            "entities": entities or []
        }
        
        # Select starting agent
        current_agent_role = self._select_start_agent(intent)
        
        # Execute agent chain
        step = 0
        while current_agent_role and step < max_steps:
            agent = self.agents.get(current_agent_role)
            if not agent:
                break
            
            result = agent.execute(current_input)
            self.results.append(result)
            
            # Prepare input for next agent
            current_input.update(result.metadata)
            current_input["previous_output"] = result.output
            
            current_agent_role = result.next_agent
            step += 1
        
        # Aggregate results
        final_output = self.results[-1].output if self.results else "No results"
        
        return {
            "answer": final_output,
            "steps": [
                {
                    "agent": r.agent.value,
                    "success": r.success,
                    "output_preview": r.output[:200] if r.output else ""
                }
                for r in self.results
            ],
            "total_steps": len(self.results)
        }
    
    def simple_query(self, query: str, intent: QueryIntent) -> str:
        """
        Execute a simple query with just search and analyze.
        
        Args:
            query: User query
            intent: Query intent
            
        Returns:
            Answer string
        """
        # Search
        searcher = self.agents[AgentRole.SEARCHER]
        search_result = searcher.execute({"query": query})
        
        if not search_result.success:
            return "Unable to search the codebase."
        
        # Analyze
        analyzer = self.agents[AgentRole.ANALYZER]
        analysis_input = {
            "query": query,
            "results": search_result.metadata.get("results", [])
        }
        analysis_result = analyzer.execute(analysis_input)
        
        return analysis_result.output
