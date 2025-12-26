"""
Orchestrator Brain - LLM-powered intelligent routing.

Analyzes requests and makes smart decisions about:
- What contexts are needed
- Which agents to run
- How to handle errors
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
import json
import logging

logger = logging.getLogger(__name__)


@dataclass
class RequestAnalysis:
    """Analysis of user request."""
    request_type: str = "feature"  # feature, bugfix, refactor, query
    complexity: str = "medium"     # simple, medium, complex
    key_entities: List[str] = field(default_factory=list)
    reasoning: str = ""
    
    @classmethod
    def from_json(cls, json_str: str) -> "RequestAnalysis":
        """Parse from LLM JSON response."""
        try:
            # Extract JSON from response
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0]
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0]
            
            data = json.loads(json_str.strip())
            return cls(
                request_type=data.get("request_type", "feature"),
                complexity=data.get("complexity", "medium"),
                key_entities=data.get("key_entities", []),
                reasoning=data.get("reasoning", "")
            )
        except (json.JSONDecodeError, KeyError, IndexError):
            return cls()


@dataclass
class AgentFlowDecision:
    """Decision about which agents to run."""
    agents: List[str] = field(default_factory=list)
    reasoning: str = ""
    skip_agents: List[str] = field(default_factory=list)
    parallel_possible: bool = False
    
    @classmethod
    def from_json(cls, json_str: str) -> "AgentFlowDecision":
        """Parse from LLM JSON response."""
        try:
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0]
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0]
            
            data = json.loads(json_str.strip())
            return cls(
                agents=data.get("agents", ["pm", "navigator", "architect", "engineer", "qa"]),
                reasoning=data.get("reasoning", ""),
                skip_agents=data.get("skip_agents", []),
                parallel_possible=data.get("parallel_possible", False)
            )
        except (json.JSONDecodeError, KeyError, IndexError):
            # Default: full pipeline
            return cls(agents=["pm", "navigator", "architect", "engineer", "qa"])


@dataclass
class RetryDecision:
    """Decision about retrying an agent."""
    action: str = "continue"  # continue, retry, ask_user, abort
    reasoning: str = ""
    modified_input: Optional[str] = None
    
    @classmethod
    def from_json(cls, json_str: str) -> "RetryDecision":
        try:
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0]
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0]
            
            data = json.loads(json_str.strip())
            return cls(
                action=data.get("action", "continue"),
                reasoning=data.get("reasoning", ""),
                modified_input=data.get("modified_input")
            )
        except (json.JSONDecodeError, KeyError, IndexError):
            return cls(action="continue")


class OrchestratorBrain:
    """LLM Brain for Smart Orchestrator."""
    
    BRAIN_PROMPT = """You are the brain of an SDLC Orchestrator.
Analyze user requests and make intelligent decisions.

Available agents:
- pm: Analyze requirements, create PRD, ask clarifications
- navigator: Search and navigate codebase
- architect: Design implementation plan
- engineer: Write and modify code
- qa: Run tests and linting

Available contexts:
- code_context: Understanding of codebase (functions, classes, relationships)
- db_context: Database schema (tables, columns, foreign keys)

Always respond with valid JSON."""
    
    def __init__(self, llm=None):
        """
        Initialize brain with LLM.
        
        Args:
            llm: LLM instance with generate() method
        """
        self.llm = llm
    
    def analyze_request(
        self, 
        request: str,
        code_summary: str = "",
        db_summary: str = ""
    ) -> RequestAnalysis:
        """
        Analyze user request to determine its nature.
        
        Args:
            request: User's request text
            code_summary: Summary of code context
            db_summary: Summary of database context
            
        Returns:
            RequestAnalysis with type, complexity, entities
        """
        if not self.llm:
            return self._basic_analysis(request)
        
        prompt = f"""{self.BRAIN_PROMPT}

Analyze this request:
"{request}"

Code context summary: {code_summary[:500] if code_summary else "Not loaded yet"}
DB context summary: {db_summary[:500] if db_summary else "Not loaded yet"}

Return JSON:
{{
    "request_type": "feature|bugfix|refactor|query",
    "complexity": "simple|medium|complex",
    "key_entities": ["entity1", "entity2"],
    "reasoning": "brief explanation"
}}"""
        
        try:
            response = self.llm.generate(prompt, max_tokens=300)
            return RequestAnalysis.from_json(response)
        except Exception as e:
            logger.warning(f"Brain analysis failed: {e}")
            return self._basic_analysis(request)
    
    def _basic_analysis(self, request: str) -> RequestAnalysis:
        """Basic analysis without LLM."""
        request_lower = request.lower()
        
        # Detect type
        if any(w in request_lower for w in ["fix", "bug", "error", "issue"]):
            request_type = "bugfix"
        elif any(w in request_lower for w in ["refactor", "cleanup", "improve"]):
            request_type = "refactor"
        elif any(w in request_lower for w in ["find", "search", "where", "what"]):
            request_type = "query"
        else:
            request_type = "feature"
        
        # Detect complexity
        if len(request.split()) < 10:
            complexity = "simple"
        elif len(request.split()) > 50:
            complexity = "complex"
        else:
            complexity = "medium"
        
        return RequestAnalysis(
            request_type=request_type,
            complexity=complexity,
            key_entities=[],
            reasoning="Basic keyword analysis"
        )
    
    def decide_agent_flow(
        self, 
        request: str, 
        analysis: RequestAnalysis
    ) -> AgentFlowDecision:
        """
        Decide which agents to run and in what order.
        
        Args:
            request: User's request
            analysis: RequestAnalysis from analyze_request
            
        Returns:
            AgentFlowDecision with ordered agent list
        """
        if not self.llm:
            return self._basic_agent_flow(analysis)
        
        prompt = f"""{self.BRAIN_PROMPT}

Request: "{request}"
Analysis: {analysis.request_type}, {analysis.complexity}
Key entities: {analysis.key_entities}

Decide which agents to run and in what order.

Rules:
- Simple query → just navigator
- Feature request → pm → navigator → architect → engineer → qa
- Bugfix → navigator → engineer → qa
- Refactor → architect → engineer → qa
- Skip qa if user says "quick" or "no test"

Return JSON:
{{
    "agents": ["pm", "navigator", ...],
    "reasoning": "why this flow",
    "skip_agents": [],
    "parallel_possible": false
}}"""
        
        try:
            response = self.llm.generate(prompt, max_tokens=300)
            return AgentFlowDecision.from_json(response)
        except Exception as e:
            logger.warning(f"Brain flow decision failed: {e}")
            return self._basic_agent_flow(analysis)
    
    def _basic_agent_flow(self, analysis: RequestAnalysis) -> AgentFlowDecision:
        """Basic agent flow without LLM."""
        if analysis.request_type == "query":
            agents = ["navigator"]
        elif analysis.request_type == "bugfix":
            agents = ["navigator", "engineer", "qa"]
        elif analysis.request_type == "refactor":
            agents = ["architect", "engineer", "qa"]
        else:
            agents = ["pm", "navigator", "architect", "engineer", "qa"]
        
        return AgentFlowDecision(
            agents=agents,
            reasoning=f"Default flow for {analysis.request_type}"
        )
    
    def should_retry_agent(
        self, 
        agent_name: str, 
        result: Any, 
        error: Optional[str]
    ) -> RetryDecision:
        """
        Decide what to do when an agent fails or produces unclear results.
        
        Args:
            agent_name: Name of the agent
            result: Agent's result object
            error: Error message if any
            
        Returns:
            RetryDecision with action to take
        """
        if not self.llm:
            # Simple rule-based decision
            if error:
                return RetryDecision(action="abort", reasoning=str(error))
            return RetryDecision(action="continue")
        
        prompt = f"""{self.BRAIN_PROMPT}

Agent "{agent_name}" completed with:
Error: {error or "None"}
Result summary: {str(result)[:500] if result else "None"}

What should we do?
1. continue - proceed to next agent
2. retry - try this agent again with modifications
3. ask_user - need clarification from user
4. abort - cannot proceed

Return JSON:
{{
    "action": "continue|retry|ask_user|abort",
    "reasoning": "why this decision",
    "modified_input": null
}}"""
        
        try:
            response = self.llm.generate(prompt, max_tokens=200)
            return RetryDecision.from_json(response)
        except Exception as e:
            logger.warning(f"Brain retry decision failed: {e}")
            if error:
                return RetryDecision(action="abort", reasoning=str(error))
            return RetryDecision(action="continue")
