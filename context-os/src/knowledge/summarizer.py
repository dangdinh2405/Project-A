"""
Hierarchical summarizer for code context.

Generates multi-level summaries from function → file → module → project.
Supports both local LLMs (Foundry/Ollama) and cloud (Gemini).
"""

from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
import json

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import CodeNode, NodeType
from config import get_settings

# Try to import local LLM module
try:
    from llm import create_llm, BaseLLM, LLMProvider
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False

try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


@dataclass
class Summary:
    """A summary at a specific level."""
    id: str
    level: str  # function, file, module, project
    name: str
    content: str
    children_ids: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SummaryTree:
    """Hierarchical summary tree for a codebase."""
    project_summary: Optional[Summary] = None
    module_summaries: Dict[str, Summary] = field(default_factory=dict)
    file_summaries: Dict[str, Summary] = field(default_factory=dict)
    function_summaries: Dict[str, Summary] = field(default_factory=dict)


class HierarchicalSummarizer:
    """
    Generates hierarchical summaries for code.
    
    Uses Gemini LLM to create summaries at multiple levels:
    - Function/Method level
    - File/Module level
    - Package level
    - Project level
    """
    
    FUNCTION_PROMPT = """Summarize the following code function/method in 1-2 sentences. 
Focus on: what it does, its inputs/outputs, and any important side effects.

Code:
```
{code}
```

Summary:"""

    FILE_PROMPT = """Summarize the following file based on its function summaries.
Describe the main purpose of this file and its key components in 2-3 sentences.

File: {file_name}

Function Summaries:
{function_summaries}

File Summary:"""

    MODULE_PROMPT = """Summarize the following module/package based on its file summaries.
Describe what this module does, its main responsibilities, and how files relate to each other.

Module: {module_name}

File Summaries:
{file_summaries}

Module Summary:"""

    PROJECT_PROMPT = """Create a high-level summary of this project based on its module summaries.
Describe:
1. The project's main purpose
2. Key components and their responsibilities
3. Overall architecture pattern

Module Summaries:
{module_summaries}

Project Summary:"""

    def __init__(
        self, 
        api_key: Optional[str] = None, 
        model: Optional[str] = None,
        use_local: bool = True,
        cache: Optional[Any] = None  # HierarchicalSummaryCache
    ):
        """
        Initialize the summarizer.
        
        Args:
            api_key: Google AI API key (optional, for Gemini)
            model: Model name
            use_local: Whether to try local LLM first (Foundry/Ollama)
            cache: Optional HierarchicalSummaryCache for persistent caching
        """
        settings = get_settings()
        self._cache: Dict[str, Summary] = {}
        self._llm: Optional[Any] = None
        self._use_local = use_local
        self._summary_cache = cache  # Hierarchical cache
        
        # Try to use local LLM first
        if use_local and LLM_AVAILABLE:
            try:
                self._llm = create_llm()
                if self._llm.is_available():
                    self.model_name = self._llm.model_name
                    self.provider = self._llm.provider_name
                    print(f"[Summarizer] Using local LLM: {self.provider} ({self.model_name})")
                    return
                else:
                    self._llm = None
            except Exception as e:
                print(f"[Summarizer] Local LLM not available: {e}")
                self._llm = None
        
        # Fallback to Gemini
        if GENAI_AVAILABLE:
            self.api_key = api_key or settings.gemini_api_key
            if self.api_key:
                self.model_name = model or settings.llm_model
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel(self.model_name)
                self.provider = "gemini"
                print(f"[Summarizer] Using Gemini: {self.model_name}")
                return
        
        raise RuntimeError(
            "No LLM available. Start Foundry/Ollama locally, or set GEMINI_API_KEY."
        )
    
    def _generate(self, prompt: str, max_tokens: int = 500) -> str:
        """Generate text using available LLM (local or Gemini)."""
        try:
            # Use local LLM if available
            if self._llm is not None:
                return self._llm.generate(prompt, max_tokens=max_tokens, temperature=0.3)
            
            # Fallback to Gemini
            response = self.model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    max_output_tokens=max_tokens,
                    temperature=0.3
                )
            )
            return response.text.strip()
            
        except Exception as e:
            return f"Error generating summary: {str(e)}"
    
    def summarize_function(self, node: CodeNode) -> Summary:
        """
        Generate summary for a function/method.
        
        Args:
            node: CodeNode representing the function
            
        Returns:
            Summary object
        """
        # Check cache
        if node.id in self._cache:
            return self._cache[node.id]
        
        # If docstring exists, use it as base
        if node.docstring:
            content = node.docstring
        else:
            # Generate summary
            prompt = self.FUNCTION_PROMPT.format(code=node.content[:3000])
            content = self._generate(prompt, max_tokens=150)
        
        summary = Summary(
            id=node.id,
            level="function",
            name=node.name,
            content=content,
            metadata={
                "file_path": node.file_path,
                "start_line": node.start_line,
                "end_line": node.end_line,
                "signature": node.signature
            }
        )
        
        self._cache[node.id] = summary
        return summary
    
    def summarize_file(self, file_path: str, nodes: List[CodeNode]) -> Summary:
        """
        Generate summary for a file.
        
        Args:
            file_path: Path to the file
            nodes: List of CodeNodes in the file
            
        Returns:
            Summary object
        """
        cache_key = f"file:{file_path}"
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        # Get function summaries
        function_nodes = [n for n in nodes if n.type in (NodeType.FUNCTION, NodeType.METHOD)]
        function_summaries = []
        
        for node in function_nodes[:20]:  # Limit to avoid token overflow
            func_summary = self.summarize_function(node)
            function_summaries.append(f"- {node.name}: {func_summary.content}")
        
        # Generate file summary
        file_name = Path(file_path).name
        prompt = self.FILE_PROMPT.format(
            file_name=file_name,
            function_summaries="\n".join(function_summaries) if function_summaries else "No functions defined."
        )
        
        content = self._generate(prompt, max_tokens=200)
        
        summary = Summary(
            id=cache_key,
            level="file",
            name=file_name,
            content=content,
            children_ids=[n.id for n in function_nodes],
            metadata={"file_path": file_path}
        )
        
        self._cache[cache_key] = summary
        return summary
    
    def summarize_module(self, module_name: str, file_summaries: List[Summary]) -> Summary:
        """
        Generate summary for a module/package.
        
        Args:
            module_name: Name of the module
            file_summaries: List of file summaries
            
        Returns:
            Summary object
        """
        cache_key = f"module:{module_name}"
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        # Format file summaries
        file_summary_text = "\n".join([
            f"- {s.name}: {s.content}" for s in file_summaries[:15]
        ])
        
        prompt = self.MODULE_PROMPT.format(
            module_name=module_name,
            file_summaries=file_summary_text
        )
        
        content = self._generate(prompt, max_tokens=300)
        
        summary = Summary(
            id=cache_key,
            level="module",
            name=module_name,
            content=content,
            children_ids=[s.id for s in file_summaries]
        )
        
        self._cache[cache_key] = summary
        return summary
    
    def summarize_project(self, project_name: str, module_summaries: List[Summary]) -> Summary:
        """
        Generate high-level project summary.
        
        Args:
            project_name: Name of the project
            module_summaries: List of module summaries
            
        Returns:
            Summary object
        """
        cache_key = f"project:{project_name}"
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        # Format module summaries
        module_summary_text = "\n".join([
            f"### {s.name}\n{s.content}" for s in module_summaries[:10]
        ])
        
        prompt = self.PROJECT_PROMPT.format(
            module_summaries=module_summary_text
        )
        
        content = self._generate(prompt, max_tokens=500)
        
        summary = Summary(
            id=cache_key,
            level="project",
            name=project_name,
            content=content,
            children_ids=[s.id for s in module_summaries]
        )
        
        self._cache[cache_key] = summary
        return summary
    
    def build_summary_tree(
        self, 
        nodes: List[CodeNode], 
        project_name: str = "Project",
        show_progress: bool = True
    ) -> SummaryTree:
        """
        Build complete hierarchical summary tree.
        
        Args:
            nodes: All code nodes from the codebase
            project_name: Name of the project
            show_progress: Whether to print progress
            
        Returns:
            SummaryTree with all levels
        """
        tree = SummaryTree()
        
        # Group nodes by file
        files: Dict[str, List[CodeNode]] = {}
        for node in nodes:
            if node.file_path not in files:
                files[node.file_path] = []
            files[node.file_path].append(node)
        
        if show_progress:
            print(f"Building summary tree for {len(files)} files...")
        
        # Generate function summaries
        func_count = 0
        for file_path, file_nodes in files.items():
            for node in file_nodes:
                if node.type in (NodeType.FUNCTION, NodeType.METHOD):
                    summary = self.summarize_function(node)
                    tree.function_summaries[node.id] = summary
                    func_count += 1
        
        if show_progress:
            print(f"  Generated {func_count} function summaries")
        
        # Generate file summaries
        file_summaries = []
        for file_path, file_nodes in files.items():
            summary = self.summarize_file(file_path, file_nodes)
            tree.file_summaries[file_path] = summary
            file_summaries.append(summary)
        
        if show_progress:
            print(f"  Generated {len(file_summaries)} file summaries")
        
        # Group files by module (parent directory)
        modules: Dict[str, List[Summary]] = {}
        for file_path, summary in tree.file_summaries.items():
            module_path = str(Path(file_path).parent)
            module_name = Path(module_path).name or "root"
            if module_name not in modules:
                modules[module_name] = []
            modules[module_name].append(summary)
        
        # Generate module summaries
        module_summaries = []
        for module_name, mod_file_summaries in modules.items():
            summary = self.summarize_module(module_name, mod_file_summaries)
            tree.module_summaries[module_name] = summary
            module_summaries.append(summary)
        
        if show_progress:
            print(f"  Generated {len(module_summaries)} module summaries")
        
        # Generate project summary
        tree.project_summary = self.summarize_project(project_name, module_summaries)
        
        if show_progress:
            print("  Generated project summary")
        
        return tree
    
    def update_summary_tree(
        self,
        tree: SummaryTree,
        changed_files: List[str],
        nodes: List[CodeNode],
        project_name: str = "Project"
    ) -> SummaryTree:
        """
        Incrementally update summary tree for changed files only.
        
        Much more efficient than rebuilding entire tree for large codebases.
        Only regenerates summaries for files that changed, then updates
        affected modules and project summary.
        
        Args:
            tree: Existing SummaryTree to update
            changed_files: List of file paths that changed
            nodes: All code nodes (or just nodes for changed files)
            project_name: Name of the project
            
        Returns:
            Updated SummaryTree
        """
        if not changed_files:
            return tree
        
        print(f"Incrementally updating summaries for {len(changed_files)} changed files...")
        
        # Clear cache for changed files
        for file_path in changed_files:
            cache_key = f"file:{file_path}"
            if cache_key in self._cache:
                del self._cache[cache_key]
            
            # Also clear function summaries for this file
            keys_to_remove = [
                k for k, v in self._cache.items() 
                if isinstance(v, Summary) and v.metadata.get("file_path") == file_path
            ]
            for k in keys_to_remove:
                del self._cache[k]
        
        # Group changed nodes by file
        changed_file_nodes: Dict[str, List[CodeNode]] = {}
        for node in nodes:
            if node.file_path in changed_files:
                if node.file_path not in changed_file_nodes:
                    changed_file_nodes[node.file_path] = []
                changed_file_nodes[node.file_path].append(node)
        
        # Update function summaries
        for file_path, file_nodes in changed_file_nodes.items():
            # Remove old function summaries for this file
            old_func_ids = [
                k for k in tree.function_summaries.keys()
                if tree.function_summaries[k].metadata.get("file_path") == file_path
            ]
            for func_id in old_func_ids:
                del tree.function_summaries[func_id]
            
            # Add new function summaries
            for node in file_nodes:
                if node.type in (NodeType.FUNCTION, NodeType.METHOD):
                    summary = self.summarize_function(node)
                    tree.function_summaries[node.id] = summary
        
        # Update file summaries
        affected_modules = set()
        for file_path in changed_files:
            if file_path in changed_file_nodes:
                summary = self.summarize_file(file_path, changed_file_nodes[file_path])
                tree.file_summaries[file_path] = summary
                
                # Track affected module
                module_name = Path(file_path).parent.name or "root"
                affected_modules.add(module_name)
            elif file_path in tree.file_summaries:
                # File was deleted
                del tree.file_summaries[file_path]
                module_name = Path(file_path).parent.name or "root"
                affected_modules.add(module_name)
        
        # Regenerate affected module summaries
        for module_name in affected_modules:
            # Get all file summaries for this module
            module_file_summaries = [
                summary for path, summary in tree.file_summaries.items()
                if (Path(path).parent.name or "root") == module_name
            ]
            
            if module_file_summaries:
                # Clear module cache
                cache_key = f"module:{module_name}"
                if cache_key in self._cache:
                    del self._cache[cache_key]
                
                summary = self.summarize_module(module_name, module_file_summaries)
                tree.module_summaries[module_name] = summary
            elif module_name in tree.module_summaries:
                # Module is now empty
                del tree.module_summaries[module_name]
        
        # Regenerate project summary
        cache_key = f"project:{project_name}"
        if cache_key in self._cache:
            del self._cache[cache_key]
        
        module_summaries = list(tree.module_summaries.values())
        tree.project_summary = self.summarize_project(project_name, module_summaries)
        
        print(f"  Updated {len(changed_files)} files, {len(affected_modules)} modules")
        
        return tree
    
    def get_context_for_query(
        self, 
        tree: SummaryTree, 
        level: str = "file",
        max_tokens: int = None
    ) -> str:
        """
        Get formatted context at a specific level with optional token budget.
        
        Args:
            tree: SummaryTree to extract from
            level: Level of detail (project, module, file, function)
            max_tokens: Optional max tokens (rough estimate: 4 chars = 1 token)
            
        Returns:
            Formatted string context
        """
        result = self._build_context(tree, level)
        
        # Apply token budget if specified
        if max_tokens:
            max_chars = max_tokens * 4  # Rough estimate
            if len(result) > max_chars:
                result = result[:max_chars] + "\n\n... [truncated for token budget]"
        
        return result
    
    def _build_context(self, tree: SummaryTree, level: str) -> str:
        """Build context string for a given level."""
        if level == "project" and tree.project_summary:
            return f"# Project Overview\n{tree.project_summary.content}"
        
        elif level == "module":
            parts = ["# Module Summaries"]
            for name, summary in tree.module_summaries.items():
                parts.append(f"\n## {name}\n{summary.content}")
            return "\n".join(parts)
        
        elif level == "file":
            parts = ["# File Summaries"]
            for path, summary in tree.file_summaries.items():
                parts.append(f"\n## {summary.name}\n{summary.content}")
            return "\n".join(parts)
        
        else:  # function
            parts = ["# Function Summaries"]
            for node_id, summary in tree.function_summaries.items():
                parts.append(f"\n### {summary.name}\n{summary.content}")
            return "\n".join(parts)
    
    def get_adaptive_context(
        self,
        tree: SummaryTree,
        query: str,
        max_tokens: int = 2000
    ) -> str:
        """
        Get context adaptively based on query and token budget.
        
        Starts with project-level summary, then adds relevant modules/files
        until token budget is reached.
        
        Args:
            tree: SummaryTree
            query: User query to match relevance
            max_tokens: Maximum tokens for context
            
        Returns:
            Optimized context string within token budget
        """
        max_chars = max_tokens * 4
        parts = []
        current_chars = 0
        
        # 1. Always include project summary (highest level)
        if tree.project_summary:
            project_text = f"# Project Overview\n{tree.project_summary.content}\n"
            parts.append(project_text)
            current_chars += len(project_text)
        
        # 2. Add module summaries (sorted by potential relevance to query)
        query_lower = query.lower()
        
        # Score modules by name similarity to query
        scored_modules = []
        for name, summary in tree.module_summaries.items():
            score = 0
            if name.lower() in query_lower or query_lower in name.lower():
                score += 10
            if any(word in summary.content.lower() for word in query_lower.split()):
                score += 5
            scored_modules.append((score, name, summary))
        
        # Sort by score descending
        scored_modules.sort(key=lambda x: -x[0])
        
        # 3. Add modules until budget reached
        if scored_modules:
            parts.append("\n# Relevant Modules")
            for score, name, summary in scored_modules:
                module_text = f"\n## {name}\n{summary.content}\n"
                if current_chars + len(module_text) > max_chars * 0.7:  # Reserve 30% for files
                    break
                parts.append(module_text)
                current_chars += len(module_text)
        
        # 4. Add most relevant file summaries
        scored_files = []
        for path, summary in tree.file_summaries.items():
            score = 0
            if summary.name.lower() in query_lower:
                score += 10
            if any(word in summary.content.lower() for word in query_lower.split()):
                score += 5
            scored_files.append((score, path, summary))
        
        scored_files.sort(key=lambda x: -x[0])
        
        if scored_files and current_chars < max_chars:
            parts.append("\n# Relevant Files")
            for score, path, summary in scored_files[:5]:  # Top 5 files
                file_text = f"\n## {summary.name}\n{summary.content}\n"
                if current_chars + len(file_text) > max_chars:
                    break
                parts.append(file_text)
                current_chars += len(file_text)
        
        return "".join(parts)
    
    def get_compact_summary(self, tree: SummaryTree, max_tokens: int = 500) -> str:
        """
        Get a compact summary of the entire codebase.
        
        Useful for providing minimal context to LLMs.
        
        Args:
            tree: SummaryTree
            max_tokens: Maximum tokens
            
        Returns:
            Compact summary string
        """
        parts = []
        
        # Project summary only
        if tree.project_summary:
            parts.append(f"**Project**: {tree.project_summary.content}")
        
        # One-line per module
        parts.append("\n**Modules**:")
        for name, summary in tree.module_summaries.items():
            # Take first sentence only
            first_sentence = summary.content.split('.')[0] + '.'
            parts.append(f"- {name}: {first_sentence}")
        
        result = "\n".join(parts)
        
        # Apply token limit
        max_chars = max_tokens * 4
        if len(result) > max_chars:
            result = result[:max_chars] + "..."
        
        return result
    
    def get_summary_for_files(
        self, 
        tree: SummaryTree, 
        file_paths: List[str],
        include_functions: bool = False
    ) -> str:
        """
        Get summaries for specific files only.
        
        Useful when query context is already known.
        
        Args:
            tree: SummaryTree
            file_paths: List of file paths to include
            include_functions: Whether to include function-level summaries
            
        Returns:
            Formatted context for specified files
        """
        parts = []
        
        for file_path in file_paths:
            if file_path in tree.file_summaries:
                summary = tree.file_summaries[file_path]
                parts.append(f"## {summary.name}\n{summary.content}")
                
                if include_functions:
                    # Find function summaries for this file
                    for func_id, func_summary in tree.function_summaries.items():
                        if func_summary.metadata.get("file_path") == file_path:
                            parts.append(f"  - {func_summary.name}: {func_summary.content}")
        
        return "\n\n".join(parts) if parts else "No summaries found for specified files."
    
    def clear_cache(self):
        """Clear the summary cache."""
        self._cache.clear()
    
    def save_cache(self, file_path: str):
        """Save cache to file."""
        data = {
            k: {
                "id": v.id,
                "level": v.level,
                "name": v.name,
                "content": v.content,
                "children_ids": v.children_ids,
                "metadata": v.metadata
            }
            for k, v in self._cache.items()
        }
        
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load_cache(self, file_path: str):
        """Load cache from file."""
        if not Path(file_path).exists():
            return
        
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        for k, v in data.items():
            self._cache[k] = Summary(
                id=v["id"],
                level=v["level"],
                name=v["name"],
                content=v["content"],
                children_ids=v.get("children_ids", []),
                metadata=v.get("metadata", {})
            )
