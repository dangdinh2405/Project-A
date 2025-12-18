"""
Gemini LLM provider for Context OS.

Uses Google's Gemini API for text generation.
"""

from typing import Optional, List

from .base import BaseLLM, LLMConfig

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    try:
        import google.generativeai as genai
        types = None
        GENAI_AVAILABLE = True
    except ImportError:
        GENAI_AVAILABLE = False


class GeminiLLM(BaseLLM):
    """
    LLM provider using Google Gemini API.
    
    Requires: google-genai package and API key.
    
    Example:
        llm = GeminiLLM(api_key="your-key")
        response = llm.generate("Explain this code")
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-2.0-flash",
        config: Optional[LLMConfig] = None
    ):
        """
        Initialize Gemini LLM.
        
        Args:
            api_key: Google AI API key
            model: Gemini model name
            config: Optional LLMConfig
        """
        if not GENAI_AVAILABLE:
            raise ImportError("google-genai or google-generativeai package required")
        
        if config is None:
            config = LLMConfig(model=model)
        
        super().__init__(config)
        
        self._api_key = api_key
        self._model_name = model
        
        # Use new google.genai API
        if types is not None:
            self._client = genai.Client(api_key=api_key)
            self._use_new_api = True
        else:
            # Fallback to old API
            genai.configure(api_key=api_key)
            self._model = genai.GenerativeModel(model)
            self._use_new_api = False
    
    @property
    def model_name(self) -> str:
        return self._model_name
    
    @property
    def provider_name(self) -> str:
        return "gemini"
    
    def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stop: Optional[List[str]] = None
    ) -> str:
        """
        Generate text using Gemini API.
        """
        try:
            if self._use_new_api:
                # New google.genai API
                config = types.GenerateContentConfig(
                    max_output_tokens=max_tokens or self.config.max_tokens,
                    temperature=temperature if temperature is not None else self.config.temperature
                )
                
                response = self._client.models.generate_content(
                    model=self._model_name,
                    contents=prompt,
                    config=config
                )
                
                return response.text.strip()
            else:
                # Old google.generativeai API
                generation_config = {
                    "max_output_tokens": max_tokens or self.config.max_tokens,
                    "temperature": temperature if temperature is not None else self.config.temperature
                }
                
                response = self._model.generate_content(prompt, generation_config=generation_config)
                return response.text.strip()
            
        except Exception as e:
            return f"Error: {str(e)}"
    
    def generate_with_system(
        self,
        prompt: str,
        system_prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None
    ) -> str:
        """Generate with system prompt."""
        combined = f"{system_prompt}\n\n{prompt}"
        return self.generate(combined, max_tokens, temperature)
    
    def is_available(self) -> bool:
        """Check if Gemini API is available."""
        return self._api_key is not None

