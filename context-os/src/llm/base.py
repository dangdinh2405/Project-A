"""
Base LLM interface for Context OS.

Defines the abstract interface that all LLM providers must implement.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


@dataclass
class LLMConfig:
    """Configuration for LLM providers."""
    model: str = "qwen2.5-coder:14b"
    base_url: str = "http://127.0.0.1:54329"
    api_key: Optional[str] = None
    temperature: float = 0.3
    max_tokens: int = 2000
    timeout: int = 60
    
    # Additional parameters
    top_p: float = 0.9
    top_k: int = 40
    stop_sequences: List[str] = field(default_factory=list)


class BaseLLM(ABC):
    """Abstract base class for LLM providers."""
    
    def __init__(self, config: Optional[LLMConfig] = None):
        """
        Initialize the LLM.
        
        Args:
            config: LLM configuration
        """
        self.config = config or LLMConfig()
    
    @property
    @abstractmethod
    def model_name(self) -> str:
        """Get the model name."""
        pass
    
    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Get the provider name (e.g., 'foundry', 'ollama', 'gemini')."""
        pass
    
    @abstractmethod
    def generate(
        self, 
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stop: Optional[List[str]] = None
    ) -> str:
        """
        Generate text from a prompt.
        
        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            stop: Stop sequences
            
        Returns:
            Generated text
        """
        pass
    
    def generate_with_system(
        self,
        prompt: str,
        system_prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None
    ) -> str:
        """
        Generate with a system prompt.
        
        Args:
            prompt: User prompt
            system_prompt: System/context prompt
            max_tokens: Maximum tokens
            temperature: Sampling temperature
            
        Returns:
            Generated text
        """
        combined = f"{system_prompt}\n\nUser: {prompt}"
        return self.generate(combined, max_tokens, temperature)
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if the LLM service is available."""
        pass
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model_name}, provider={self.provider_name})"
