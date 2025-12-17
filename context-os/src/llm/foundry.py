"""
Foundry LLM provider for Context OS.

Connects to local Foundry server using OpenAI-compatible client.
Supports Qwen, Llama, Mistral, and other models.
"""

from typing import Optional, List

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

from .base import BaseLLM, LLMConfig


class FoundryLLM(BaseLLM):
    """
    LLM provider using Foundry local server.
    
    Uses OpenAI client library to connect to Foundry server.
    Default endpoint: http://127.0.0.1:49358/v1
    
    Example:
        llm = FoundryLLM()
        response = llm.generate("Explain this code: def hello(): pass")
    """
    
    def __init__(
        self, 
        config: Optional[LLMConfig] = None,
        base_url: str = "http://127.0.0.1:49358/v1",
        model: str = "qwen2.5-coder-14b-instruct-trtrtx-gpu:2"
    ):
        """
        Initialize Foundry LLM.
        
        Args:
            config: LLM configuration (overrides other params)
            base_url: Foundry server URL (should end with /v1)
            model: Model name
        """
        if not OPENAI_AVAILABLE:
            raise ImportError("openai package required: pip install openai")
        
        if config is None:
            config = LLMConfig(base_url=base_url, model=model)
        
        super().__init__(config)
        
        # Ensure base_url ends with /v1
        base_url = self.config.base_url.rstrip('/')
        if not base_url.endswith('/v1'):
            base_url = f"{base_url}/v1"
        
        self._base_url = base_url
        self._model = self.config.model
        
        # Create OpenAI client
        self._client = OpenAI(
            base_url=self._base_url,
            api_key="not-needed"  # Local server doesn't need key
        )
    
    @property
    def model_name(self) -> str:
        return self._model
    
    @property
    def provider_name(self) -> str:
        return "foundry"
    
    def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stop: Optional[List[str]] = None
    ) -> str:
        """
        Generate text using Foundry's OpenAI-compatible API.
        
        Args:
            prompt: Input prompt
            max_tokens: Max tokens to generate
            temperature: Sampling temperature
            stop: Stop sequences
            
        Returns:
            Generated text
        """
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens or self.config.max_tokens,
                temperature=temperature if temperature is not None else self.config.temperature,
                stop=stop
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            return f"Error: {str(e)}"
    
    def generate_with_system(
        self,
        prompt: str,
        system_prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None
    ) -> str:
        """
        Generate with system prompt using chat format.
        
        Args:
            prompt: User message
            system_prompt: System message
            max_tokens: Max tokens
            temperature: Temperature
            
        Returns:
            Generated text
        """
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=max_tokens or self.config.max_tokens,
                temperature=temperature if temperature is not None else self.config.temperature
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            return f"Error: {str(e)}"
    
    def is_available(self) -> bool:
        """Check if Foundry server is running."""
        try:
            # Try listing models
            models = self._client.models.list()
            return len(models.data) > 0
        except:
            # Try a simple generation
            try:
                response = self.generate("hi", max_tokens=1)
                return not response.startswith("Error:")
            except:
                return False
    
    def list_models(self) -> List[str]:
        """List available models on Foundry server."""
        try:
            models = self._client.models.list()
            return [m.id for m in models.data]
        except:
            return [self._model]  # Return current model as fallback


