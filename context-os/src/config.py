"""
Configuration management for Context OS.

Uses Pydantic Settings for type-safe configuration with environment variable support.
"""

from pathlib import Path
from typing import List, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

class Settings(BaseSettings):
    """Main configuration for Context OS."""
    
    model_config = SettingsConfigDict(
        env_prefix="CONTEXT_OS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
    # API Keys (optional when using local embedders like Nomic)
    gemini_api_key: Optional[str] = Field(
        default=api_key,
        description="Google Gemini API key for embeddings and LLM (optional for local embedders)"
    )
    
    # Database Paths
    data_dir: Path = Field(
        default=Path("./data"),
        description="Root directory for all data storage"
    )
    vector_db_path: Path = Field(
        default=Path("./data/vector_db"),
        description="Path to LanceDB vector database"
    )
    graph_db_path: Path = Field(
        default=Path("./data/graph_db"),
        description="Path to KuzuDB graph database"
    )
    
    # LLM Settings
    embedding_model: str = Field(
        default="models/text-embedding-004",
        description="Gemini embedding model name"
    )
    llm_model: str = Field(
        default="gemini-2.0-flash",
        description="Gemini LLM model for generation"
    )
    
    # Local LLM Settings (Foundry/Ollama)
    llm_provider: str = Field(
        default="foundry",
        description="LLM provider: 'foundry', 'ollama', or 'gemini'"
    )
    llm_base_url: str = Field(
        default="http://127.0.0.1:49358/v1",
        description="Base URL for local LLM server (Foundry/Ollama)"
    )
    local_llm_model: str = Field(
        default="qwen2.5-coder-14b-instruct-trtrtx-gpu:2",
        description="Local LLM model name"
    )
    
    # Embedder Settings
    embedder_type: str = Field(
        default="nomic",
        description="Embedding provider: 'nomic' (local), 'gemini' (API)"
    )
    nomic_model: str = Field(
        default="nomic-ai/nomic-embed-text-v1.5",
        description="Nomic model name from HuggingFace"
    )
    embedder_device: str = Field(
        default="auto",
        description="Device for local embedder: 'cuda', 'cpu', or 'auto'"
    )
    
    # Token Limits
    max_context_tokens: int = Field(
        default=50000,
        description="Maximum tokens for context compilation"
    )
    max_embedding_batch_size: int = Field(
        default=100,
        description="Maximum batch size for embedding generation"
    )
    
    # Supported Languages
    supported_languages: List[str] = Field(
        default=["python", "javascript", "typescript", "go", "java"],
        description="Programming languages supported for AST parsing"
    )
    
    # Retrieval Settings
    default_search_limit: int = Field(
        default=10,
        description="Default number of results for search queries"
    )
    similarity_threshold: float = Field(
        default=0.7,
        description="Minimum similarity score for vector search results"
    )
    
    # Reranker Settings
    reranker_model: str = Field(
        default="BAAI/bge-reranker-v2-m3",
        description="Cross-encoder model for reranking"
    )
    reranker_top_k_input: int = Field(
        default=50,
        description="Number of candidates to pass to reranker"
    )
    reranker_top_k_output: int = Field(
        default=10,
        description="Number of results to return after reranking"
    )
    reranker_device: str = Field(
        default="auto",
        description="Device for reranker: 'cuda', 'cpu', or 'auto'"
    )
    
    # Query Expansion Settings
    query_expansion_enabled: bool = Field(
        default=True,
        description="Enable LLM-based query expansion"
    )
    query_expansion_max: int = Field(
        default=5,
        description="Maximum number of expanded queries"
    )
    
    # Chunking Settings
    chunking_method: str = Field(
        default="tree_sitter_method_level",
        description="Chunking strategy for code"
    )
    chunk_min_tokens: int = Field(
        default=50,
        description="Minimum tokens per chunk"
    )
    chunk_max_tokens: int = Field(
        default=500,
        description="Maximum tokens per chunk"
    )
    use_graph_context: bool = Field(
        default=True,
        description="Include graph context (parent, siblings) in results"
    )
    
    # Uncertainty Thresholds
    high_confidence_threshold: float = Field(
        default=0.8,
        description="Threshold above which to proceed with confidence"
    )
    low_confidence_threshold: float = Field(
        default=0.5,
        description="Threshold below which to ask clarifying questions"
    )
    
    def ensure_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.vector_db_path.mkdir(parents=True, exist_ok=True)
        # Note: graph_db_path is created by KuzuDB itself


# Global settings instance
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Get or create the global settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.ensure_directories()
    return _settings


def configure(overrides: dict) -> Settings:
    """Configure settings with custom overrides."""
    global _settings
    _settings = Settings(**overrides)
    _settings.ensure_directories()
    return _settings
