"""
Context OS Facade - Full access to Context OS capabilities.

This facade provides a single entry point for agents to access
all Context OS features through a clean, unified interface.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import sys

# Add context-os src to path
CONTEXT_OS_PATH = Path(__file__).parent.parent.parent / "context-os" / "src"
sys.path.insert(0, str(CONTEXT_OS_PATH))


@dataclass
class SearchResult:
    """Result from code search."""
    id: str
    name: str
    file_path: str
    node_type: str
    content: str
    score: float
    start_line: int
    end_line: int


@dataclass
class CodeNode:
    """Code element (function, class, etc)."""
    id: str
    name: str
    node_type: str
    file_path: str
    start_line: int
    end_line: int
    signature: Optional[str] = None


@dataclass
class ImportInfo:
    """Import information."""
    module: str
    names: List[str]
    is_from_import: bool


@dataclass
class FileStructure:
    """Structure of a file."""
    path: str
    classes: List[str]
    functions: List[str]
    imports: List[str]


@dataclass
class DependencyTree:
    """Dependency tree for a file."""
    root: str
    dependencies: Dict[str, List[str]]
    depth: int


@dataclass
class Summary:
    """Summary of code element."""
    id: str
    name: str
    level: str  # project, module, file, function
    content: str


@dataclass
class CompiledContext:
    """Compiled context for LLM prompts."""
    content: str
    token_count: int
    modules_included: List[str]
    files_included: List[str]


@dataclass 
class ModuleInfo:
    """Module information."""
    name: str
    file_count: int
    node_count: int
    summary: str


class ContextOSFacade:
    """
    Complete access to Context OS capabilities.
    
    Provides both high-level (compiled context) and low-level
    (direct data) access to all Context OS features.
    
    Example:
        facade = ContextOSFacade(codebase_path="./my_project")
        
        # High-level: Get compiled context for LLM
        context = facade.compile_context("user auth", "architect")
        
        # Low-level: Get specific data
        results = facade.search_code("UserFactory")
        callers = facade.find_callers("create_user")
    """
    
    def __init__(
        self,
        codebase_path: str,
        db_path: str = ".context-os",
        auto_init: bool = True
    ):
        """
        Initialize Context OS Facade.
        
        Args:
            codebase_path: Path to the codebase to analyze
            db_path: Path for Context OS databases
            auto_init: Auto-initialize stores if they exist
        """
        self.codebase_path = Path(codebase_path)
        self.db_path = Path(db_path)
        
        # Lazy-loaded components
        self._vector_store = None
        self._graph_store = None
        self._summary_cache = None
        self._hierarchical_index = None
        self._context_compiler = None
        self._embedder = None
        self._ast_parser = None
        self._meta_rag = None  # Meta-RAG retriever
        
        if auto_init:
            self._init_components()
    
    def _init_components(self):
        """Initialize Context OS components."""
        try:
            from knowledge import (
                VectorStore, CodeGraph, 
                HierarchicalSummaryCache, HierarchicalIndex
            )
            from context import SmartContextCompiler
            from embeddings import create_embedder
            from ingestion import ASTParser
            # Initialize embedder
            self._embedder = create_embedder()
            
            # Vector store
            vector_path = self.db_path / "vectors"
            if vector_path.exists():
                self._vector_store = VectorStore(
                    db_path=str(vector_path),
                    embedder=self._embedder
                )
            
            # Graph store
            graph_path = self.db_path / "graph"
            if graph_path.exists():
                self._graph_store = CodeGraph(str(graph_path))
            
            # Summary cache
            cache_path = self.db_path / "cache"
            self._summary_cache = HierarchicalSummaryCache(str(cache_path))
            
            # Hierarchical index
            index_path = self.db_path / "indices"
            if index_path.exists():
                self._hierarchical_index = HierarchicalIndex(
                    str(index_path),
                    embedder=self._embedder
                )
            
            # Context compiler
            self._context_compiler = SmartContextCompiler(
                summary_cache=self._summary_cache,
                hierarchical_index=self._hierarchical_index,
                graph_store=self._graph_store,
                project_name=self.codebase_path.name
            )
            
            
            self._ast_parser = ASTParser()

            # Initialize Meta-RAG retriever
            try:
                from retrieval import HybridRetriever, get_reranker, QueryExpander
                from enhanced import UncertaintyDetector
                from meta_rag import MetaRAGRetriever, QueryDecomposer, ReflectionAgent
                
                # Create hybrid retriever
                self._hybrid_retriever = HybridRetriever(
                    vector_store=self._vector_store,
                    graph_store=self._graph_store
                )
                
                # Create Meta-RAG
                self._meta_rag = MetaRAGRetriever(
                    hybrid_retriever=self._hybrid_retriever,
                    decomposer=QueryDecomposer(),
                    reflection=ReflectionAgent(),
                    uncertainty=UncertaintyDetector(),
                    reranker=get_reranker(),
                    expander=QueryExpander()
                )
            except Exception as e:
                print(f"[ContextOSFacade] Meta-RAG not available: {e}")
                self._meta_rag = None
            
        except ImportError as e:
            print(f"[ContextOSFacade] Warning: Some components not available: {e}")
        except Exception as e:
            print(f"[ContextOSFacade] Error initializing: {e}")
    
    # ========== SEARCH (Vector + Graph) ==========
    
    def search_code(self, query: str, limit: int = 10) -> List[SearchResult]:
        """
        Semantic code search.
        
        Args:
            query: Natural language query
            limit: Maximum results
            
        Returns:
            List of matching code elements
        """
        if not self._hierarchical_index:
            return []
        
        results = self._hierarchical_index.search(
            query, 
            top_modules=5,
            top_results=limit,
            min_module_score=-10000
        )
        
        return [
            SearchResult(
                id=r.id,
                name=r.name,
                file_path=r.file_path,
                node_type=r.node_type,
                content=r.content,
                score=r.score,
                start_line=0,
                end_line=0
            )
            for r in results
        ]
    
    def search_modules(self, query: str, limit: int = 5) -> List[ModuleInfo]:
        """
        Search at module level only.
        
        Args:
            query: Search query
            limit: Maximum modules
            
        Returns:
            List of matching modules with info
        """
        if not self._hierarchical_index:
            return []
        
        results = self._hierarchical_index.search_modules_only(query, limit)
        
        return [
            ModuleInfo(
                name=info.name,
                file_count=info.file_count,
                node_count=info.node_count,
                summary=info.summary
            )
            for info, score in results
        ]
    
    def search_in_file(self, file_path: str, query: str) -> List[SearchResult]:
        """
        Search within a specific file.
        
        Args:
            file_path: Path to file
            query: Search query
            
        Returns:
            Matching elements in that file
        """
        all_results = self.search_code(query, limit=50)
        return [r for r in all_results if r.file_path == file_path]
    
    # ========== GRAPH RELATIONSHIPS ==========
    
    def find_callers(self, name: str) -> List[CodeNode]:
        """
        Find functions/methods that call this.
        
        Args:
            name: Function or method name
            
        Returns:
            List of callers
        """
        if not self._graph_store:
            return []
        
        try:
            callers = self._graph_store.find_callers(name)
            return [
                CodeNode(
                    id=c.id if hasattr(c, 'id') else c.get('id', ''),
                    name=c.name if hasattr(c, 'name') else c.get('name', ''),
                    node_type=c.type if hasattr(c, 'type') else c.get('type', ''),
                    file_path=c.file_path if hasattr(c, 'file_path') else c.get('file_path', ''),
                    start_line=c.start_line if hasattr(c, 'start_line') else c.get('start_line', 0),
                    end_line=c.end_line if hasattr(c, 'end_line') else c.get('end_line', 0)
                )
                for c in callers
            ]
        except Exception:
            return []
    
    def find_callees(self, name: str) -> List[CodeNode]:
        """
        Find functions/methods that this calls.
        
        Args:
            name: Function or method name
            
        Returns:
            List of callees
        """
        if not self._graph_store:
            return []
        
        try:
            callees = self._graph_store.find_callees(name)
            return [
                CodeNode(
                    id=c.id if hasattr(c, 'id') else c.get('id', ''),
                    name=c.name if hasattr(c, 'name') else c.get('name', ''),
                    node_type=c.type if hasattr(c, 'type') else c.get('type', ''),
                    file_path=c.file_path if hasattr(c, 'file_path') else c.get('file_path', ''),
                    start_line=c.start_line if hasattr(c, 'start_line') else c.get('start_line', 0),
                    end_line=c.end_line if hasattr(c, 'end_line') else c.get('end_line', 0)
                )
                for c in callees
            ]
        except Exception:
            return []
    
    def find_imports(self, file_path: str) -> List[ImportInfo]:
        """
        Get imports for a file.
        
        Args:
            file_path: Path to file
            
        Returns:
            List of imports
        """
        if not self._graph_store:
            return []
        
        try:
            imports = self._graph_store.find_imports(file_path)
            return [
                ImportInfo(
                    module=imp.get('module', ''),
                    names=imp.get('names', []),
                    is_from_import=imp.get('is_from', False)
                )
                for imp in imports
            ]
        except Exception:
            return []
    
    def find_importers(self, file_path: str) -> List[str]:
        """
        Find files that import this file.
        
        Args:
            file_path: Path to file
            
        Returns:
            List of importing file paths
        """
        if not self._graph_store:
            return []
        
        try:
            return self._graph_store.find_importers(file_path)
        except Exception:
            return []
    
    def get_call_chain(
        self, 
        from_name: str, 
        to_name: str
    ) -> Optional[List[str]]:
        """
        Find call path from one function to another.
        
        Args:
            from_name: Starting function
            to_name: Target function
            
        Returns:
            List of function names in call chain, or None if no path
        """
        if not self._graph_store:
            return None
        
        try:
            return self._graph_store.find_path(from_name, to_name)
        except Exception:
            return None
    
    def get_dependency_tree(
        self, 
        file_path: str, 
        depth: int = 3
    ) -> DependencyTree:
        """
        Get dependency tree for a file.
        
        Args:
            file_path: Root file
            depth: Maximum depth
            
        Returns:
            Dependency tree
        """
        deps: Dict[str, List[str]] = {}
        
        if self._graph_store:
            try:
                # Build tree recursively
                def add_deps(path: str, current_depth: int):
                    if current_depth > depth or path in deps:
                        return
                    imports = self.find_imports(path)
                    deps[path] = [imp.module for imp in imports]
                    for imp in imports:
                        # Try to resolve to file path
                        add_deps(imp.module, current_depth + 1)
                
                add_deps(file_path, 0)
            except Exception:
                pass
        
        return DependencyTree(
            root=file_path,
            dependencies=deps,
            depth=depth
        )
    
    # ========== SUMMARIES (Multi-level Cache) ==========
    
    def get_project_summary(self) -> Summary:
        """Get project-level summary."""
        if self._summary_cache:
            cached = self._summary_cache.get("project", "")
            if cached:
                return Summary(
                    id="project",
                    name=self.codebase_path.name,
                    level="project",
                    content=cached.content
                )
        
        return Summary(
            id="project",
            name=self.codebase_path.name,
            level="project",
            content=f"Project: {self.codebase_path.name}"
        )
    
    def get_module_summary(self, module_name: str) -> Summary:
        """Get module-level summary."""
        if self._summary_cache:
            cached = self._summary_cache.get("module", module_name)
            if cached:
                return Summary(
                    id=f"module:{module_name}",
                    name=module_name,
                    level="module",
                    content=cached.content
                )
        
        return Summary(
            id=f"module:{module_name}",
            name=module_name,
            level="module",
            content=f"Module: {module_name}"
        )
    
    def get_file_summary(self, file_path: str) -> Summary:
        """
        Get file-level summary (lazy - generates on first request).
        """
        if self._summary_cache:
            cached = self._summary_cache.get("file", file_path)
            if cached:
                return Summary(
                    id=f"file:{file_path}",
                    name=Path(file_path).name,
                    level="file",
                    content=cached.content
                )
        
        # LAZY: Generate summary on-demand
        content = self.get_file_content(file_path)
        if content and len(content) > 50:
            summary_text = self._generate_file_summary(file_path, content)
            if summary_text:
                return Summary(
                    id=f"file:{file_path}",
                    name=Path(file_path).name,
                    level="file",
                    content=summary_text
                )
        
        return Summary(
            id=f"file:{file_path}",
            name=Path(file_path).name,
            level="file",
            content=f"File: {file_path}"
        )
    
    def get_function_summary(self, func_name: str) -> Summary:
        """
        Get function-level summary (lazy - generates on first request).
        """
        if self._summary_cache:
            cached = self._summary_cache.get("function", func_name)
            if cached:
                return Summary(
                    id=f"function:{func_name}",
                    name=func_name,
                    level="function",
                    content=cached.content
                )
        
        # LAZY: Generate summary on-demand
        code = self.get_function_code(func_name)
        if code:
            summary_text = self._generate_function_summary(func_name, code)
            if summary_text:
                return Summary(
                    id=f"function:{func_name}",
                    name=func_name,
                    level="function",
                    content=summary_text
                )
        
        return Summary(
            id=f"function:{func_name}",
            name=func_name,
            level="function",
            content=f"Function: {func_name}"
        )
    
    def _generate_file_summary(self, file_path: str, content: str) -> str:
        """Generate and cache file summary lazily."""
        try:
            from llm import create_llm
            from knowledge.summary_cache import CachedSummary
            
            llm = create_llm()
            prompt = f"Summarize this code file in 2-3 sentences:\n\nFile: {Path(file_path).name}\n\n{content[:2000]}"
            summary = llm.generate(prompt, max_tokens=200)
            
            # Cache it
            if self._summary_cache:
                self._summary_cache.put("file", file_path, CachedSummary(
                    id=f"file:{Path(file_path).name}",
                    level="file",
                    name=Path(file_path).name,
                    content=summary
                ))
            
            return summary
        except Exception:
            return None
    
    def _generate_function_summary(self, func_name: str, code: str) -> str:
        """Generate and cache function summary lazily."""
        try:
            from llm import create_llm
            from knowledge.summary_cache import CachedSummary
            
            llm = create_llm()
            prompt = f"Summarize this function in 1-2 sentences:\n\n{code[:1000]}"
            summary = llm.generate(prompt, max_tokens=100)
            
            # Cache it
            if self._summary_cache:
                self._summary_cache.put("function", func_name, CachedSummary(
                    id=f"function:{func_name}",
                    level="function",
                    name=func_name,
                    content=summary
                ))
            
            return summary
        except Exception:
            return None
    
    # ========== CONTEXT COMPILATION ==========
    
    # Agent-specific context strategies
    AGENT_STRATEGIES = {
        "pm": {
            "components": ["project_summary", "directory_tree", "module_summaries", "search"],
            "search_limit": 5,
            "budget": {"summary": 0.35, "tree": 0.25, "modules": 0.25, "search": 0.15}
        },
        "navigator": {
            "components": ["search", "graph_relations", "file_summaries"],
            "search_limit": 20,
            "budget": {"search": 0.60, "graph": 0.25, "files": 0.15}
        },
        "architect": {
            "components": ["module_summaries", "file_contents", "dependencies", "search"],
            "search_limit": 10,
            "budget": {"modules": 0.30, "code": 0.40, "deps": 0.15, "search": 0.15}
        },
        "engineer": {
            "components": ["file_contents", "function_code", "related_files"],
            "search_limit": 5,
            "budget": {"target": 0.55, "related": 0.30, "context": 0.15}
        },
        "qa": {
            "components": ["test_files", "search", "error_context"],
            "search_limit": 10,
            "budget": {"tests": 0.40, "search": 0.40, "errors": 0.20}
        },
        "general": {
            "components": ["project_summary", "search"],
            "search_limit": 10,
            "budget": {"summary": 0.40, "search": 0.60}
        }
    }
    
    def compile_context(
        self, 
        query: str, 
        agent_type: str = "general",
        budget: int = 8000
    ) -> CompiledContext:
        """
        Compile optimized context for LLM prompt based on agent type.
        
        Each agent gets different context components:
        - PM: Project summary, directory tree, module overviews
        - Navigator: Search results, graph relationships
        - Architect: Module details, file contents, dependencies
        - Engineer: Target files, function code, related code
        - QA: Test files, search results, error context
        
        Args:
            query: Task or question
            agent_type: pm, navigator, architect, engineer, qa
            budget: Token budget (chars / 4)
            
        Returns:
            Compiled context with relevant information
        """
        strategy = self.AGENT_STRATEGIES.get(agent_type, self.AGENT_STRATEGIES["general"])
        char_budget = budget * 4  # Rough token to char conversion
        
        parts = []
        modules_included = []
        files_included = []
        
        # Build context based on strategy components
        for component in strategy["components"]:
            component_budget = int(char_budget * strategy["budget"].get(component, 0.2))
            
            if component == "project_summary":
                content = self._get_project_context(component_budget)
                if content:
                    parts.append(("## Project Overview", content))
                    
            elif component == "directory_tree":
                tree = self.get_codebase_tree(depth=3)
                if tree:
                    parts.append(("## Directory Structure", f"```\n{tree[:component_budget]}\n```"))
                    
            elif component == "module_summaries":
                content, mods = self._get_module_context(query, component_budget)
                if content:
                    parts.append(("## Module Summaries", content))
                    modules_included.extend(mods)
                    
            elif component == "search":
                content, files = self._get_search_context(query, strategy["search_limit"], component_budget)
                if content:
                    parts.append(("## Relevant Code", content))
                    files_included.extend(files)
                    
            elif component == "graph_relations":
                content = self._get_graph_context(query, component_budget)
                if content:
                    parts.append(("## Code Relationships", content))
                    
            elif component == "file_contents":
                content, files = self._get_file_context(query, component_budget)
                if content:
                    parts.append(("## File Contents", content))
                    files_included.extend(files)
                    
            elif component == "function_code":
                content = self._get_function_context(query, component_budget)
                if content:
                    parts.append(("## Function Code", content))
                    
            elif component == "dependencies":
                content = self._get_dependency_context(query, component_budget)
                if content:
                    parts.append(("## Dependencies", content))
        
        # Combine parts
        full_content = ""
        for title, content in parts:
            full_content += f"\n{title}\n{content}\n"
        
        return CompiledContext(
            content=full_content.strip(),
            token_count=len(full_content) // 4,
            modules_included=list(set(modules_included)),
            files_included=list(set(files_included))
        )
    
    def _get_project_context(self, budget: int) -> str:
        """Get project-level context."""
        summary = self.get_project_summary()
        if summary and summary.content:
            return summary.content[:budget]
        return ""
    
    def _get_module_context(self, query: str, budget: int) -> tuple:
        """Get module summaries relevant to query."""
        modules = []
        content_parts = []
        
        if self._summary_cache:
            # Get all module summaries
            modules_dir = Path(self.db_path) / "cache" / "modules"
            if modules_dir.exists():
                import json
                for f in modules_dir.glob("*.json"):
                    try:
                        data = json.loads(f.read_text())
                        mod_name = data.get("name", f.stem)
                        mod_content = data.get("content", "")
                        if mod_content:
                            content_parts.append(f"**{mod_name}**: {mod_content}")
                            modules.append(mod_name)
                    except:
                        pass
        
        content = "\n\n".join(content_parts)
        return content[:budget], modules
    
    def _get_search_context(self, query: str, limit: int, budget: int) -> tuple:
        """Get semantic search results."""
        results = self.search_code(query, limit=limit)
        files = []
        content_parts = []
        
        for r in results:
            files.append(r.file_path)
            snippet = f"**{r.name}** ({r.node_type}) - {Path(r.file_path).name}\n"
            if r.content:
                snippet += f"```\n{r.content[:500]}\n```"
            content_parts.append(snippet)
        
        content = "\n\n".join(content_parts)
        return content[:budget], files
    
    def _get_graph_context(self, query: str, budget: int) -> str:
        """Get code relationships from graph."""
        if not self._graph:
            return ""
        
        parts = []
        # Find nodes matching query
        nodes = self._graph.find_by_name(query)
        
        for node in nodes[:5]:
            callers = self._graph.find_callers(node.id)
            callees = self._graph.find_callees(node.id)
            
            if callers or callees:
                parts.append(f"**{node.name}**:")
                if callers:
                    parts.append(f"  Called by: {[c.name for c in callers[:5]]}")
                if callees:
                    parts.append(f"  Calls: {[c.name for c in callees[:5]]}")
        
        return "\n".join(parts)[:budget]
    
    def _get_file_context(self, query: str, budget: int) -> tuple:
        """Get file contents relevant to query."""
        results = self.search_code(query, limit=3)
        seen_files = set()
        content_parts = []
        files = []
        
        for r in results:
            if r.file_path not in seen_files:
                seen_files.add(r.file_path)
                files.append(r.file_path)
                
                file_content = self.get_file_content(r.file_path)
                if file_content:
                    content_parts.append(f"**{Path(r.file_path).name}**\n```\n{file_content[:1000]}\n```")
        
        return "\n\n".join(content_parts)[:budget], files
    
    def _get_function_context(self, query: str, budget: int) -> str:
        """Get function code matching query."""
        code = self.get_function_code(query)
        if code:
            return f"```\n{code[:budget]}\n```"
        return ""
    
    def _get_dependency_context(self, query: str, budget: int) -> str:
        """Get dependency information."""
        if not self._graph:
            return ""
        
        results = self.search_code(query, limit=3)
        parts = []
        
        for r in results:
            imports = self._graph.find_imports(r.file_path) if hasattr(self._graph, 'find_imports') else []
            if imports:
                parts.append(f"**{Path(r.file_path).name}** imports: {[i.name for i in imports[:10]]}")
        
        return "\n".join(parts)[:budget]
    
    def compile_for_task(self, task: str) -> CompiledContext:
        """Compile context for a task (general agent type)."""
        return self.compile_context(task, "general")
    
    # ========== CODE RETRIEVAL ==========
    
    def get_file_content(self, path: str) -> str:
        """Get full file content."""
        try:
            full_path = self.codebase_path / path
            if full_path.exists():
                return full_path.read_text(encoding='utf-8')
            
            # Try as absolute path
            if Path(path).exists():
                return Path(path).read_text(encoding='utf-8')
        except Exception:
            pass
        return ""
    
    def get_function_code(self, name: str) -> Optional[str]:
        """Get code for a specific function."""
        results = self.search_code(name, limit=5)
        for r in results:
            if r.name == name and r.node_type in ('function', 'method'):
                return r.content
        return None
    
    def get_class_code(self, name: str) -> Optional[str]:
        """Get code for a specific class."""
        results = self.search_code(name, limit=5)
        for r in results:
            if r.name == name and r.node_type == 'class':
                return r.content
        return None
    
    def get_lines(self, path: str, start: int, end: int) -> str:
        """Get specific line range from file."""
        content = self.get_file_content(path)
        if not content:
            return ""
        
        lines = content.split('\n')
        return '\n'.join(lines[start-1:end])
    
    # ========== AST / STRUCTURE ==========
    
    def get_file_structure(self, path: str) -> FileStructure:
        """Get structure of a file (classes, functions, imports)."""
        classes = []
        functions = []
        imports = []
        
        if self._ast_parser:
            try:
                content = self.get_file_content(path)
                if content:
                    nodes = self._ast_parser.parse_code(content, path)
                    for node in nodes:
                        if node.type.value == 'class':
                            classes.append(node.name)
                        elif node.type.value in ('function', 'method'):
                            functions.append(node.name)
            except Exception:
                pass
        
        # Get imports from graph
        import_infos = self.find_imports(path)
        imports = [f"{imp.module}" for imp in import_infos]
        
        return FileStructure(
            path=path,
            classes=classes,
            functions=functions,
            imports=imports
        )
    
    def get_signature(self, name: str) -> Optional[str]:
        """Get function/class signature."""
        results = self.search_code(name, limit=5)
        for r in results:
            if r.name == name:
                # Extract first line as signature
                lines = r.content.split('\n')
                if lines:
                    return lines[0]
        return None
    
    def list_files(self, pattern: str = "*.py") -> List[Path]:
        """List files matching pattern."""
        return list(self.codebase_path.glob(f"**/{pattern}"))
    
    def get_codebase_tree(self, depth: int = 3) -> str:
        """Get directory tree of codebase."""
        lines = []
        
        def add_tree(path: Path, prefix: str, current_depth: int):
            if current_depth > depth:
                return
            
            entries = sorted(path.iterdir(), key=lambda x: (x.is_file(), x.name))
            
            for i, entry in enumerate(entries):
                if entry.name.startswith('.') or entry.name in ('__pycache__', 'node_modules', '.git'):
                    continue
                
                is_last = i == len(entries) - 1
                connector = "└── " if is_last else "├── "
                lines.append(f"{prefix}{connector}{entry.name}")
                
                if entry.is_dir():
                    extension = "    " if is_last else "│   "
                    add_tree(entry, prefix + extension, current_depth + 1)
        
        lines.append(self.codebase_path.name + "/")
        add_tree(self.codebase_path, "", 1)
        
        return '\n'.join(lines)
    
    # ========== UTILITY ==========
    
    def is_initialized(self) -> bool:
        """Check if facade is properly initialized."""
        return self._embedder is not None
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about indexed codebase."""
        stats = {
            "codebase_path": str(self.codebase_path),
            "db_path": str(self.db_path),
            "vector_store": self._vector_store is not None,
            "graph_store": self._graph_store is not None,
            "summary_cache": self._summary_cache is not None,
            "hierarchical_index": self._hierarchical_index is not None,
        }
        
        if self._hierarchical_index:
            idx_stats = self._hierarchical_index.get_stats()
            stats.update({
                "modules": idx_stats.get("module_count", 0),
                "total_nodes": idx_stats.get("total_nodes", 0),
            })
        elif self._vector_store:
            # Fallback: count from vector store
            try:
                count = self._vector_store.count()
                stats["total_nodes"] = count
                stats["modules"] = 0
            except:
                stats["total_nodes"] = 0
                stats["modules"] = 0
        
        stats["meta_rag_available"] = self._meta_rag is not None
        
        return stats
    
    # ========== META-RAG RETRIEVAL ==========
    
    def meta_search(
        self, 
        query: str, 
        verbose: bool = False
    ) -> "MetaRAGResult":
        """
        Perform Meta-RAG retrieval with iterative refinement.
        
        Features:
        - Query decomposition for complex queries
        - Self-reflection loop for low confidence results
        - Cross-encoder reranking
        - Confidence scoring
        
        Args:
            query: Search query
            verbose: Print progress
            
        Returns:
            MetaRAGResult with results, confidence, and metadata
            
        Example:
            result = facade.meta_search("How does auth work and where is it used?")
            print(f"Confidence: {result.confidence.overall}")
            print(f"Iterations: {result.iterations}")
            for r in result.results[:5]:
                print(f"  - {r.name}: {r.score:.2f}")
        """
        if not self._meta_rag:
            raise RuntimeError("Meta-RAG not initialized. Missing dependencies.")
        
        self._meta_rag.config.verbose = verbose
        return self._meta_rag.retrieve(query)
    
    def smart_search(
        self, 
        query: str, 
        confidence_threshold: float = 0.7,
        max_iterations: int = 3
    ) -> List[SearchResult]:
        """
        Smart search with automatic refinement until confident.
        
        Args:
            query: Search query
            confidence_threshold: Minimum acceptable confidence
            max_iterations: Maximum refinement attempts
            
        Returns:
            List of search results
        """
        if not self._meta_rag:
            # Fallback to basic search
            return self.search_code(query)
        
        # Configure
        self._meta_rag.config.confidence_threshold = confidence_threshold
        self._meta_rag.config.max_iterations = max_iterations
        
        result = self._meta_rag.retrieve(query)
        return result.results
    
    def search_with_reflection(
        self, 
        query: str
    ) -> tuple:
        """
        Search with full reflection log.
        
        Returns:
            Tuple of (results, confidence, reflection_log)
        """
        if not self._meta_rag:
            results = self.search_code(query)
            return results, None, []
        
        result = self._meta_rag.retrieve(query)
        return result.results, result.confidence, result.reflection_log
    
    def is_meta_rag_available(self) -> bool:
        """Check if Meta-RAG is available."""
        return self._meta_rag is not None
    
    # ═══════════════════════════════════════════════════════════════════
    # Database Context Methods
    # ═══════════════════════════════════════════════════════════════════
    
    def get_database_context(
        self,
        credentials: "DatabaseCredentials",
        force_refresh: bool = False,
        llm=None
    ) -> "DatabaseContext":
        """
        Get database context with schema and LLM summaries.
        
        Caches result to .context-os/db_context.json.
        
        Args:
            credentials: Database connection credentials
            force_refresh: If True, ignore cache and re-fetch
            llm: LLM instance for generating summaries
            
        Returns:
            DatabaseContext with schema, relationships, and summaries
            
        Raises:
            AuthenticationError: Wrong password
            ConnectionError: Timeout or unreachable
        """
        from database import (
            DatabaseConnector, 
            SchemaExtractor, 
            SchemaSummarizer,
            DatabaseContext
        )
        from datetime import datetime
        
        # Check cache first
        cache_path = self.db_path / "db_context.json"
        
        if cache_path.exists() and not force_refresh:
            cached = DatabaseContext.load_from_file(str(cache_path))
            if cached:
                print(f"📂 Loaded DB context from cache")
                return cached
        
        # Connect to database
        print(f"🔌 Connecting to {credentials.db_type.value}://{credentials.host}...")
        connector = DatabaseConnector(credentials)
        connector.connect()
        
        try:
            # Extract schema
            print("📊 Extracting schema...")
            extractor = SchemaExtractor(connector)
            schema_data = extractor.extract_full_schema()
            
            # Summarize with LLM
            print("🧠 Generating summaries...")
            summarizer = SchemaSummarizer(llm)
            summaries = summarizer.summarize_schema(
                schema_data["tables"],
                schema_data.get("relationships", [])
            )
            er_description = summarizer.generate_er_description(
                schema_data["tables"],
                schema_data.get("relationships", [])
            )
            
            # Create context
            db_context = DatabaseContext(
                db_type=credentials.db_type.value,
                database_name=credentials.database,
                tables=schema_data["tables"],
                relationships=schema_data.get("relationships", []),
                indexes=schema_data.get("indexes", []),
                table_summaries=summaries,
                er_description=er_description,
                key_patterns=schema_data.get("key_patterns", []),
                cached_at=datetime.now().isoformat()
            )
            
            # Save to cache
            db_context.save_to_file(str(cache_path))
            print(f"✅ DB context cached: {len(db_context.tables)} tables")
            
            return db_context
            
        finally:
            connector.disconnect()
    
    def is_db_context_cached(self) -> bool:
        """Check if database context is cached."""
        cache_path = self.db_path / "db_context.json"
        return cache_path.exists()
    
    def load_cached_db_context(self) -> "Optional[DatabaseContext]":
        """Load database context from cache if exists."""
        from database import DatabaseContext
        cache_path = self.db_path / "db_context.json"
        if cache_path.exists():
            return DatabaseContext.load_from_file(str(cache_path))
        return None
