"""
Base Agent for Multi-Agent System.

All agents inherit from this base class which provides:
- Context OS integration via facade
- Shared context access
- LLM integration
- Common utility methods
"""

from abc import ABC, abstractmethod
from typing import Optional, Any, Dict
from pathlib import Path
import sys

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent))
CONTEXT_OS_PATH = Path(__file__).parent.parent.parent / "context-os" / "src"
sys.path.insert(0, str(CONTEXT_OS_PATH))


class BaseAgent(ABC):
    """
    Abstract base class for all agents.
    
    Provides:
    - Integration with Context OS via ContextOSFacade
    - Access to SharedContext for inter-agent communication
    - LLM integration for reasoning
    
    Example:
        class NavigatorAgent(BaseAgent):
            def run(self, query: str) -> NavigationResult:
                # Use self.facade to search
                results = self.facade.search_code(query)
                
                # Use self.llm for reasoning
                analysis = self.llm.generate(prompt)
                
                # Store in shared context
                self.shared.set_navigation_result(result)
                
                return result
    """
    
    def __init__(
        self,
        name: str,
        facade: Any = None,  # ContextOSFacade
        shared: Any = None,  # SharedContext
        llm: Any = None,
        verbose: bool = True
    ):
        """
        Initialize agent.
        
        Args:
            name: Agent name (e.g., "navigator", "architect")
            facade: ContextOSFacade instance
            shared: SharedContext instance
            llm: LLM instance for reasoning
            verbose: Print debug messages
        """
        self.name = name
        self.facade = facade
        self.shared = shared
        self.llm = llm
        self.verbose = verbose
        
        # Initialize LLM if not provided
        if self.llm is None:
            self._init_llm()
    
    def _init_llm(self):
        """Initialize LLM from Context OS."""
        try:
            from llm import create_llm
            self.llm = create_llm()
            if self.verbose:
                print(f"[{self.name}] LLM initialized: {self.llm.provider_name}")
        except Exception as e:
            if self.verbose:
                print(f"[{self.name}] Warning: Could not initialize LLM: {e}")
    
    @abstractmethod
    def run(self, *args, **kwargs) -> Any:
        """
        Execute the agent's main task.
        
        Must be implemented by subclasses.
        """
        pass
    
    def generate(self, prompt: str, max_tokens: int = 2000) -> str:
        """
        Generate response using LLM.
        
        Args:
            prompt: The prompt to send
            max_tokens: Maximum tokens in response
            
        Returns:
            Generated text
        """
        if self.llm is None:
            raise RuntimeError("LLM not initialized")
        
        return self.llm.generate(prompt, max_tokens=max_tokens)
    
    def log(self, message: str):
        """Print log message if verbose."""
        if self.verbose:
            print(f"[{self.name}] {message}")
    
    def get_context(self, query: str, budget: int = 8000) -> str:
        """
        Get compiled context for a query.
        
        Args:
            query: The query or task
            budget: Token budget
            
        Returns:
            Compiled context string
        """
        if self.facade is None:
            return ""
        
        context = self.facade.compile_context(query, self.name, budget)
        return context.content
    
    def search(self, query: str, limit: int = 10) -> list:
        """
        Search codebase.
        
        Args:
            query: Search query
            limit: Max results
            
        Returns:
            List of search results
        """
        if self.facade is None:
            return []
        
        return self.facade.search_code(query, limit)
    
    def send_message(self, receiver: str, msg_type: Any, content: Any):
        """
        Send message to another agent via shared context.
        
        Args:
            receiver: Target agent name
            msg_type: MessageType enum
            content: Message content
        """
        if self.shared:
            self.shared.send_message(self.name, receiver, msg_type, content)
    
    def get_messages(self) -> list:
        """Get messages sent to this agent."""
        if self.shared:
            return self.shared.get_messages(receiver=self.name)
        return []
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"
