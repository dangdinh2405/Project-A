"""
Core data models for Context OS.

These models are used across all layers of the system.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional
from datetime import datetime


class NodeType(Enum):
    """Types of code nodes in the AST."""
    FILE = "file"
    MODULE = "module"
    CLASS = "class"
    FUNCTION = "function"
    METHOD = "method"
    VARIABLE = "variable"
    IMPORT = "import"
    DECORATOR = "decorator"
    COMMENT = "comment"


class EdgeType(Enum):
    """Types of relationships between code nodes."""
    CALLS = "calls"
    IMPORTS = "imports"
    INHERITS = "inherits"
    CONTAINS = "contains"
    DECORATES = "decorates"
    REFERENCES = "references"
    DEPENDS_ON = "depends_on"


class QueryIntent(Enum):
    """Intent classification for user queries."""
    UNDERSTAND = "understand"  # "What does X do?"
    NAVIGATE = "navigate"      # "Who calls X?"
    DEBUG = "debug"            # "Why is this slow?"
    REFACTOR = "refactor"      # "How to rename X?"
    SECURITY = "security"      # "Any SQL injection risks?"
    GENERAL = "general"        # Fallback


class RetrievalStrategy(Enum):
    """Retrieval strategies for different query types."""
    VECTOR_SEARCH = "vector_search"
    GRAPH_TRAVERSAL = "graph_traversal"
    TRACE_ANALYSIS = "trace_analysis"
    HYBRID = "hybrid"
    PATTERN_MATCH = "pattern_match"


@dataclass
class CodeNode:
    """Represents a node in the code AST (function, class, module, etc.)."""
    
    id: str
    type: NodeType
    name: str
    file_path: str
    start_line: int
    end_line: int
    content: str
    language: str = "python"
    docstring: Optional[str] = None
    signature: Optional[str] = None
    children: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "type": self.type.value,
            "name": self.name,
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "content": self.content,
            "language": self.language,
            "docstring": self.docstring,
            "signature": self.signature,
            "children": self.children,
            "dependencies": self.dependencies,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "CodeNode":
        """Create from dictionary."""
        return cls(
            id=data["id"],
            type=NodeType(data["type"]),
            name=data["name"],
            file_path=data["file_path"],
            start_line=data["start_line"],
            end_line=data["end_line"],
            content=data["content"],
            language=data.get("language", "python"),
            docstring=data.get("docstring"),
            signature=data.get("signature"),
            children=data.get("children", []),
            dependencies=data.get("dependencies", []),
            metadata=data.get("metadata", {}),
        )


@dataclass
class CodeEdge:
    """Represents a relationship between two code nodes."""
    
    source_id: str
    target_id: str
    edge_type: EdgeType
    metadata: Dict = field(default_factory=dict)


@dataclass
class SearchResult:
    """Result from a search operation."""
    
    node_id: str
    content: str
    score: float
    node_type: NodeType
    file_path: str
    name: str
    start_line: int
    end_line: int
    metadata: Dict = field(default_factory=dict)


@dataclass
class RetrievalResult:
    """Combined retrieval result with source information."""
    
    results: List[SearchResult]
    strategy_used: RetrievalStrategy
    query: str
    total_found: int
    retrieval_time_ms: float
    metadata: Dict = field(default_factory=dict)


@dataclass
class ConfidenceScore:
    """Confidence assessment for retrieval or response."""
    
    overall: float  # 0.0 - 1.0
    components: Dict[str, float] = field(default_factory=dict)
    reasoning: str = ""
    suggestions: List[str] = field(default_factory=list)
    
    @property
    def is_high_confidence(self) -> bool:
        return self.overall >= 0.8
    
    @property
    def is_low_confidence(self) -> bool:
        return self.overall < 0.5


@dataclass
class BudgetAllocation:
    """Token budget allocation for different context types."""
    
    total_budget: int
    allocations: Dict[str, int] = field(default_factory=dict)
    used: Dict[str, int] = field(default_factory=dict)
    
    @property
    def remaining(self) -> int:
        return self.total_budget - sum(self.used.values())
    
    def allocate(self, category: str, tokens: int) -> bool:
        """Try to allocate tokens to a category."""
        if tokens <= self.remaining:
            self.used[category] = self.used.get(category, 0) + tokens
            return True
        return False


@dataclass
class TraceSpan:
    """Represents a span in an execution trace."""
    
    span_id: str
    parent_id: Optional[str]
    operation_name: str
    start_time: datetime
    end_time: datetime
    duration_ms: float
    status: str
    attributes: Dict = field(default_factory=dict)
    events: List[Dict] = field(default_factory=list)


@dataclass
class CodeQualityMetrics:
    """Quality metrics for a code node."""
    
    cyclomatic_complexity: int = 0
    cognitive_complexity: int = 0
    lines_of_code: int = 0
    comment_ratio: float = 0.0
    maintainability_index: float = 0.0
    issues: List[Dict] = field(default_factory=list)


@dataclass
class ArchitectureLayer:
    """Represents an architecture layer in the codebase."""
    
    name: str
    description: str
    packages: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)


@dataclass
class DomainEntity:
    """Represents a domain entity extracted from codebase."""
    
    name: str
    description: str
    source_file: str
    attributes: List[str] = field(default_factory=list)
    methods: List[str] = field(default_factory=list)


@dataclass
class APIEndpoint:
    """Represents an API endpoint."""
    
    path: str
    method: str
    handler_function: str
    file_path: str
    description: str = ""
    parameters: List[Dict] = field(default_factory=list)


@dataclass 
class Hotspot:
    """Represents a complexity hotspot in the codebase."""
    
    file_path: str
    function_name: str
    complexity_score: float
    lines_of_code: int
    reason: str


@dataclass
class CodebaseDNA:
    """High-level fingerprint of the entire codebase."""
    
    # Architecture Pattern
    architecture_type: str = "unknown"  # monolith, microservices, modular-monolith
    layers: List[ArchitectureLayer] = field(default_factory=list)
    
    # Domain Model
    core_entities: List[DomainEntity] = field(default_factory=list)
    
    # API Surface
    public_apis: List[APIEndpoint] = field(default_factory=list)
    internal_apis: List[APIEndpoint] = field(default_factory=list)
    
    # Technology Stack
    languages: Dict[str, float] = field(default_factory=dict)  # language -> percentage
    frameworks: List[str] = field(default_factory=list)
    databases: List[str] = field(default_factory=list)
    
    # Key Patterns
    design_patterns: List[str] = field(default_factory=list)
    cross_cutting_concerns: List[str] = field(default_factory=list)
    
    # Health Metrics
    complexity_hotspots: List[Hotspot] = field(default_factory=list)
    test_coverage: float = 0.0
    dependency_health: float = 0.0
    
    # Summary
    summary: str = ""
    generated_at: Optional[datetime] = None
