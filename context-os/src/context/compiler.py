"""
Smart Context Compiler for Context OS.

Compiles optimal context for LLM queries within token budget constraints.
Combines hierarchical summaries, search results, and code snippets into
a coherent context that maximizes relevance while respecting limits.

Features:
- Token budget management
- Priority-based content selection
- Hierarchical context (project → module → file → code)
- Adaptive depth based on query relevance
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Set
from pathlib import Path
import re

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))


@dataclass
class ContextBudget:
    """
    Token budget allocation for context compilation.
    
    Total budget is divided among different context layers.
    Adjust based on your LLM's context window size.
    """
    total_tokens: int = 8000
    
    # Fixed allocations (always included)
    project_overview: int = 500      # Project-level summary
    
    # Variable allocations (based on query)
    relevant_modules: int = 1500     # Top-k module summaries
    relevant_files: int = 2000       # Top-k file summaries  
    code_snippets: int = 3000        # Actual code from search
    graph_context: int = 500         # Call relationships
    
    # Reserved
    reserved: int = 500              # For query + response overhead
    
    def validate(self) -> bool:
        """Check if allocations fit within total budget."""
        used = (
            self.project_overview + 
            self.relevant_modules + 
            self.relevant_files + 
            self.code_snippets + 
            self.graph_context + 
            self.reserved
        )
        return used <= self.total_tokens
    
    def remaining(self, used: int) -> int:
        """Calculate remaining tokens."""
        return max(0, self.total_tokens - used - self.reserved)


@dataclass
class ContextSource:
    """A source of context information."""
    type: str  # project, module, file, code, graph
    name: str
    content: str
    relevance: float = 1.0
    file_path: Optional[str] = None
    line_range: Optional[tuple] = None
    
    @property
    def token_estimate(self) -> int:
        """Estimate token count (rough: 4 chars = 1 token)."""
        return len(self.content) // 4


@dataclass 
class CompiledContext:
    """
    Result of context compilation.
    
    Contains the compiled context string and metadata about
    what was included and why.
    """
    content: str
    token_count: int
    sources: List[ContextSource] = field(default_factory=list)
    
    # Metadata
    query: str = ""
    modules_included: List[str] = field(default_factory=list)
    files_included: List[str] = field(default_factory=list)
    truncated: bool = False
    
    def __str__(self) -> str:
        return self.content


class SmartContextCompiler:
    """
    Compiles optimal context for LLM queries.
    
    Combines multiple sources of information into a coherent context
    that fits within token budget while maximizing relevance.
    
    Architecture:
    ```
    Query
      │
      ▼
    ┌─────────────────┐
    │ 1. Project      │  Always included (overview)
    │    Overview     │
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │ 2. Relevant     │  Top-k modules from HierarchicalIndex
    │    Modules      │
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │ 3. Relevant     │  Files within those modules
    │    Files        │
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │ 4. Code         │  Actual code snippets
    │    Snippets     │
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │ 5. Graph        │  Call relationships (optional)
    │    Context      │
    └────────┬────────┘
             │
             ▼
        Compiled Context
    ```
    
    Example:
        compiler = SmartContextCompiler(
            summary_cache=cache,
            hierarchical_index=index,
            graph_store=graph
        )
        
        context = compiler.compile("user authentication flow")
        # Use context.content for LLM prompt
    """
    
    def __init__(
        self,
        summary_cache: Optional[Any] = None,
        hierarchical_index: Optional[Any] = None,
        graph_store: Optional[Any] = None,
        project_name: str = "Project"
    ):
        """
        Initialize the context compiler.
        
        Args:
            summary_cache: HierarchicalSummaryCache for cached summaries
            hierarchical_index: HierarchicalIndex for semantic search
            graph_store: CodeGraph for relationship queries
            project_name: Name of the project
        """
        self._summary_cache = summary_cache
        self._hierarchical_index = hierarchical_index
        self._graph_store = graph_store
        self._project_name = project_name
    
    def compile(
        self,
        query: str,
        budget: Optional[ContextBudget] = None,
        include_graph: bool = True,
        max_modules: int = 3,
        max_files: int = 5,
        max_snippets: int = 10
    ) -> CompiledContext:
        """
        Compile context for a query within token budget.
        
        Args:
            query: User's query or task description
            budget: Token budget allocation (default: 8000 tokens)
            include_graph: Include call graph relationships
            max_modules: Maximum modules to include
            max_files: Maximum files to include
            max_snippets: Maximum code snippets
            
        Returns:
            CompiledContext with optimized content
        """
        if budget is None:
            budget = ContextBudget()
        
        sources: List[ContextSource] = []
        used_tokens = 0
        modules_included: Set[str] = set()
        files_included: Set[str] = set()
        
        # 1. Project Overview (always included)
        project_ctx = self._get_project_context(budget.project_overview)
        if project_ctx:
            sources.append(project_ctx)
            used_tokens += project_ctx.token_estimate
        
        # 2. Find and include relevant modules
        if self._hierarchical_index and budget.remaining(used_tokens) > 0:
            module_sources = self._get_module_context(
                query, 
                max_modules,
                budget.relevant_modules
            )
            for src in module_sources:
                if used_tokens + src.token_estimate <= budget.total_tokens - budget.reserved:
                    sources.append(src)
                    used_tokens += src.token_estimate
                    modules_included.add(src.name)
        
        # 3. Find and include relevant files
        if self._hierarchical_index and budget.remaining(used_tokens) > 0:
            file_sources = self._get_file_context(
                query,
                max_files,
                budget.relevant_files,
                list(modules_included)
            )
            for src in file_sources:
                if used_tokens + src.token_estimate <= budget.total_tokens - budget.reserved:
                    sources.append(src)
                    used_tokens += src.token_estimate
                    if src.file_path:
                        files_included.add(src.file_path)
        
        # 4. Include code snippets
        if self._hierarchical_index and budget.remaining(used_tokens) > 0:
            code_sources = self._get_code_snippets(
                query,
                max_snippets,
                budget.code_snippets
            )
            for src in code_sources:
                if used_tokens + src.token_estimate <= budget.total_tokens - budget.reserved:
                    sources.append(src)
                    used_tokens += src.token_estimate
                    if src.file_path:
                        files_included.add(src.file_path)
        
        # 5. Include graph context (optional)
        if include_graph and self._graph_store and budget.remaining(used_tokens) > 0:
            graph_ctx = self._get_graph_context(
                list(files_included),
                budget.graph_context
            )
            if graph_ctx and used_tokens + graph_ctx.token_estimate <= budget.total_tokens - budget.reserved:
                sources.append(graph_ctx)
                used_tokens += graph_ctx.token_estimate
        
        # Compile into final context
        content = self._format_context(sources, query)
        
        return CompiledContext(
            content=content,
            token_count=self._count_tokens(content),
            sources=sources,
            query=query,
            modules_included=list(modules_included),
            files_included=list(files_included),
            truncated=used_tokens >= budget.total_tokens - budget.reserved
        )
    
    def _get_project_context(self, max_tokens: int) -> Optional[ContextSource]:
        """Get project-level overview."""
        content = f"# Project: {self._project_name}\n\n"
        
        if self._summary_cache:
            cached = self._summary_cache.get("project", "")
            if cached:
                summary = cached.content[:max_tokens * 4]  # Rough token to char
                content += f"## Overview\n{summary}\n"
        else:
            content += "## Overview\n(Project summary not available)\n"
        
        return ContextSource(
            type="project",
            name=self._project_name,
            content=content,
            relevance=1.0
        )
    
    def _get_module_context(
        self,
        query: str,
        max_modules: int,
        max_tokens: int
    ) -> List[ContextSource]:
        """Get relevant module summaries."""
        sources = []
        
        if not self._hierarchical_index:
            return sources
        
        # Search for relevant modules
        modules = self._hierarchical_index.search_modules_only(query, limit=max_modules)
        
        tokens_per_module = max_tokens // max(1, len(modules))
        
        for module_info, score in modules:
            # Get cached summary if available
            summary = ""
            if self._summary_cache:
                cached = self._summary_cache.get("module", module_info.name)
                if cached:
                    summary = cached.content
            
            if not summary:
                summary = module_info.summary or f"Module with {module_info.node_count} nodes"
            
            # Truncate to budget
            summary = summary[:tokens_per_module * 4]
            
            content = f"### {module_info.name}\n{summary}\n"
            
            sources.append(ContextSource(
                type="module",
                name=module_info.name,
                content=content,
                relevance=abs(score) if score < 0 else score  # Handle distance-based scores
            ))
        
        return sources
    
    def _get_file_context(
        self,
        query: str,
        max_files: int,
        max_tokens: int,
        preferred_modules: List[str]
    ) -> List[ContextSource]:
        """Get relevant file summaries."""
        sources = []
        
        if not self._hierarchical_index:
            return sources
        
        # Search with hierarchical index
        results = self._hierarchical_index.search(
            query,
            top_modules=len(preferred_modules) if preferred_modules else 3,
            top_results=max_files,
            min_module_score=-10000  # Accept all (distance-based scores)
        )
        
        # Group by file
        seen_files: Set[str] = set()
        tokens_per_file = max_tokens // max(1, min(len(results), max_files))
        
        for result in results:
            if result.file_path in seen_files:
                continue
            seen_files.add(result.file_path)
            
            # Get cached file summary
            summary = ""
            if self._summary_cache:
                cached = self._summary_cache.get("file", result.file_path)
                if cached:
                    summary = cached.content
            
            if not summary:
                summary = f"Contains: {result.name} ({result.node_type})"
            
            summary = summary[:tokens_per_file * 4]
            
            file_name = Path(result.file_path).name
            content = f"#### {file_name}\n{summary}\n"
            
            sources.append(ContextSource(
                type="file",
                name=file_name,
                content=content,
                relevance=abs(result.score),
                file_path=result.file_path
            ))
            
            if len(sources) >= max_files:
                break
        
        return sources
    
    def _get_code_snippets(
        self,
        query: str,
        max_snippets: int,
        max_tokens: int
    ) -> List[ContextSource]:
        """Get relevant code snippets."""
        sources = []
        
        if not self._hierarchical_index:
            return sources
        
        # Search for code
        results = self._hierarchical_index.search(
            query,
            top_modules=5,
            top_results=max_snippets,
            min_module_score=-10000
        )
        
        tokens_per_snippet = max_tokens // max(1, len(results))
        
        for result in results:
            # Format code snippet
            code = result.content[:tokens_per_snippet * 4]
            
            file_name = Path(result.file_path).name
            content = f"```python\n# {file_name}: {result.name}\n{code}\n```\n"
            
            sources.append(ContextSource(
                type="code",
                name=result.name,
                content=content,
                relevance=abs(result.score),
                file_path=result.file_path
            ))
        
        return sources
    
    def _get_graph_context(
        self,
        file_paths: List[str],
        max_tokens: int
    ) -> Optional[ContextSource]:
        """Get call graph relationships."""
        if not self._graph_store or not file_paths:
            return None
        
        try:
            relationships = []
            
            for file_path in file_paths[:5]:  # Limit files
                # Find nodes in this file
                nodes = self._graph_store.find_nodes_by_file(file_path)
                
                for node in nodes[:10]:  # Limit nodes per file
                    # Find callers
                    callers = self._graph_store.find_callers(node.id)
                    for caller in callers[:3]:
                        relationships.append(f"{caller.name} → {node.name}")
                    
                    # Find callees
                    callees = self._graph_store.find_callees(node.id)
                    for callee in callees[:3]:
                        relationships.append(f"{node.name} → {callee.name}")
            
            if not relationships:
                return None
            
            # Deduplicate and format
            unique_rels = list(set(relationships))[:20]
            content = "## Call Relationships\n"
            content += "\n".join(f"- {rel}" for rel in unique_rels)
            content = content[:max_tokens * 4]
            
            return ContextSource(
                type="graph",
                name="relationships",
                content=content,
                relevance=0.5
            )
            
        except Exception:
            return None
    
    def _format_context(
        self,
        sources: List[ContextSource],
        query: str
    ) -> str:
        """Format sources into final context string."""
        parts = []
        
        # Group sources by type
        by_type: Dict[str, List[ContextSource]] = {}
        for src in sources:
            if src.type not in by_type:
                by_type[src.type] = []
            by_type[src.type].append(src)
        
        # Project overview
        if "project" in by_type:
            for src in by_type["project"]:
                parts.append(src.content)
        
        # Modules
        if "module" in by_type:
            parts.append("\n## Relevant Modules\n")
            for src in sorted(by_type["module"], key=lambda x: -x.relevance):
                parts.append(src.content)
        
        # Files
        if "file" in by_type:
            parts.append("\n## Relevant Files\n")
            for src in sorted(by_type["file"], key=lambda x: -x.relevance):
                parts.append(src.content)
        
        # Code snippets
        if "code" in by_type:
            parts.append("\n## Code Snippets\n")
            for src in sorted(by_type["code"], key=lambda x: -x.relevance):
                parts.append(src.content)
        
        # Graph 
        if "graph" in by_type:
            parts.append("\n")
            for src in by_type["graph"]:
                parts.append(src.content)
        
        return "\n".join(parts)
    
    def _count_tokens(self, text: str) -> int:
        """Estimate token count."""
        # Rough estimate: 4 characters = 1 token
        return len(text) // 4
    
    def compile_for_agent(
        self,
        query: str,
        agent_type: str = "general",
        budget: Optional[ContextBudget] = None
    ) -> CompiledContext:
        """
        Compile context optimized for specific agent types.
        
        Args:
            query: The query or task
            agent_type: Type of agent (pm, architect, engineer, reviewer)
            budget: Token budget
            
        Returns:
            CompiledContext optimized for the agent
        """
        if budget is None:
            # Adjust budget based on agent type
            if agent_type == "pm":
                # PM needs high-level overview, less code
                budget = ContextBudget(
                    total_tokens=6000,
                    project_overview=1000,
                    relevant_modules=2000,
                    relevant_files=1500,
                    code_snippets=1000,
                    graph_context=0,
                    reserved=500
                )
            elif agent_type == "architect":
                # Architect needs structure and relationships
                budget = ContextBudget(
                    total_tokens=8000,
                    project_overview=800,
                    relevant_modules=2000,
                    relevant_files=2000,
                    code_snippets=2000,
                    graph_context=700,
                    reserved=500
                )
            elif agent_type == "engineer":
                # Engineer needs detailed code
                budget = ContextBudget(
                    total_tokens=10000,
                    project_overview=300,
                    relevant_modules=1000,
                    relevant_files=1500,
                    code_snippets=6000,
                    graph_context=700,
                    reserved=500
                )
            elif agent_type == "reviewer":
                # Reviewer needs code and context
                budget = ContextBudget(
                    total_tokens=8000,
                    project_overview=500,
                    relevant_modules=1000,
                    relevant_files=1500,
                    code_snippets=4000,
                    graph_context=500,
                    reserved=500
                )
            else:
                budget = ContextBudget()
        
        return self.compile(
            query=query,
            budget=budget,
            include_graph=(agent_type in ["architect", "engineer", "reviewer"])
        )
