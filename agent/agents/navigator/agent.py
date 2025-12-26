"""
Navigator Agent - Code Search and Locate.

Specialized agent for finding and navigating code using:
- Semantic search (Vector store)
- Graph relationships (callers, callees, imports)
- Dependency tracing
"""

from dataclasses import dataclass, field
from typing import List, Optional, Any, Dict
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from agents.base import BaseAgent


@dataclass
class NavigationResult:
    """Result from Navigator Agent."""
    query: str
    found_items: List[Any]
    relationships: Dict[str, List[str]]
    analysis: str
    suggested_files: List[str]
    module_context: str = ""
    
    def to_context(self) -> str:
        """Convert to context string for next agent."""
        parts = [
            f"## Navigation Result",
            f"Query: {self.query}",
            "",
            f"### Found Items ({len(self.found_items)})",
        ]
        
        for item in self.found_items[:15]:
            name = item.name if hasattr(item, 'name') else str(item)
            node_type = item.node_type if hasattr(item, 'node_type') else 'unknown'
            file_path = item.file_path if hasattr(item, 'file_path') else ''
            parts.append(f"- **{name}** ({node_type}) in `{file_path}`")
        
        if self.relationships:
            parts.append("")
            parts.append("### Relationships")
            for rel_type, items in self.relationships.items():
                if items:
                    parts.append(f"**{rel_type}**: {', '.join(items[:10])}")
        
        if self.suggested_files:
            parts.append("")
            parts.append("### Suggested Files to Modify")
            for f in self.suggested_files[:10]:
                parts.append(f"- `{f}`")
        
        if self.analysis:
            parts.append("")
            parts.append("### Analysis")
            parts.append(self.analysis)
        
        return "\n".join(parts)


NAVIGATOR_SYSTEM_PROMPT = """You are a Navigator Agent specialized in searching and locating code.

Your role is to:
1. Find relevant code based on queries
2. Identify relationships between code elements
3. Map dependencies and call chains
4. Suggest which files need attention

Given search results and relationships, analyze:
- Which code elements are most relevant
- How they connect to each other
- What files might need modification
- Any patterns or concerns noticed

Be precise and technical. Focus on code structure and relationships.
"""


class NavigatorAgent(BaseAgent):
    """
    Navigator Agent for code search and location.
    
    Uses Context OS to:
    - Perform semantic code search
    - Find callers/callees
    - Trace dependencies
    - Map module structure
    
    Example:
        navigator = NavigatorAgent(facade=facade, shared=shared)
        result = navigator.run("find user authentication")
        
        # Or with specific searches
        result = navigator.find_usages("UserFactory")
        result = navigator.find_dependencies("auth.py")
    """
    
    def __init__(
        self,
        facade: Any = None,
        shared: Any = None,
        llm: Any = None,
        verbose: bool = True
    ):
        super().__init__(
            name="navigator",
            facade=facade,
            shared=shared,
            llm=llm,
            verbose=verbose
        )
    
    def run(self, query: str) -> NavigationResult:
        """
        Navigate codebase based on query.
        
        Args:
            query: Natural language query (e.g., "find user authentication")
            
        Returns:
            NavigationResult with found items and relationships
        """
        self.log(f"Navigating: {query}")
        
        # Check if we have PM context
        pm_context = ""
        if self.shared and self.shared.has("pm_result"):
            pm_result = self.shared.get("pm_result")
            pm_context = pm_result.to_context()
        
        # Search code
        found_items = self._search_code(query)
        self.log(f"Found {len(found_items)} code items")
        
        # Get relationships for top items
        relationships = self._get_relationships(found_items[:5])
        self.log(f"Mapped {sum(len(v) for v in relationships.values())} relationships")
        
        # Get module context
        module_context = self._get_module_context(query)
        
        # Analyze with LLM
        analysis = self._analyze_results(
            query, found_items, relationships, pm_context
        )
        
        # Suggest files
        suggested_files = self._suggest_files(found_items, relationships)
        
        result = NavigationResult(
            query=query,
            found_items=found_items,
            relationships=relationships,
            analysis=analysis,
            suggested_files=suggested_files,
            module_context=module_context
        )
        
        # Store in shared context
        if self.shared:
            self.shared.set_navigation_result(result)
        
        return result
    
    def _search_code(self, query: str, limit: int = 20) -> List[Any]:
        """Search codebase for query using Meta-RAG."""
        if not self.facade:
            raise RuntimeError(
                "Navigator Agent requires ContextOSFacade.\n"
                "Run: python scripts/prepare_context.py <path_to_codebase>"
            )
        
        # Require meta_search
        if not hasattr(self.facade, 'is_meta_rag_available') or not self.facade.is_meta_rag_available():
            raise RuntimeError(
                "Navigator Agent requires Meta-RAG to be available.\n"
                "Ensure all Context-OS dependencies are installed."
            )
        
        result = self.facade.meta_search(query)
        self.log(f"Meta-RAG search: confidence={result.confidence.overall:.2f}, iterations={result.iterations}")
        return result.results[:limit]
    
    def _get_relationships(
        self, 
        items: List[Any]
    ) -> Dict[str, List[str]]:
        """Get relationships for found items."""
        relationships = {
            "callers": [],
            "callees": [],
            "imports": [],
        }
        
        if not self.facade:
            return relationships
        
        seen_callers = set()
        seen_callees = set()
        
        for item in items:
            name = item.name if hasattr(item, 'name') else None
            file_path = item.file_path if hasattr(item, 'file_path') else None
            
            if name:
                # Find callers
                callers = self.facade.find_callers(name)
                for c in callers:
                    caller_name = c.name if hasattr(c, 'name') else str(c)
                    if caller_name not in seen_callers:
                        relationships["callers"].append(caller_name)
                        seen_callers.add(caller_name)
                
                # Find callees
                callees = self.facade.find_callees(name)
                for c in callees:
                    callee_name = c.name if hasattr(c, 'name') else str(c)
                    if callee_name not in seen_callees:
                        relationships["callees"].append(callee_name)
                        seen_callees.add(callee_name)
            
            if file_path:
                # Find imports
                imports = self.facade.find_imports(file_path)
                for imp in imports:
                    relationships["imports"].append(imp.module)
        
        return relationships
    
    def _get_module_context(self, query: str) -> str:
        """Get relevant module summaries."""
        if not self.facade:
            return ""
        
        modules = self.facade.search_modules(query, limit=3)
        
        if not modules:
            return ""
        
        parts = ["### Relevant Modules"]
        for m in modules:
            parts.append(f"- **{m.name}**: {m.node_count} nodes, {m.file_count} files")
            if m.summary:
                parts.append(f"  {m.summary[:200]}")
        
        return "\n".join(parts)
    
    def _analyze_results(
        self,
        query: str,
        items: List[Any],
        relationships: Dict[str, List[str]],
        pm_context: str
    ) -> str:
        """Use LLM to analyze search results with smart context."""
        if not self.llm:
            return "LLM not available for analysis."
        
        # Use smart context compilation for Navigator
        extra_context = ""
        if self.facade:
            try:
                compiled = self.facade.compile_context(
                    query=query,
                    agent_type="navigator",
                    budget=4000  # Navigator needs search-heavy context
                )
                extra_context = compiled.content
            except:
                pass
        
        # Build items summary
        items_summary = []
        for item in items[:10]:
            name = item.name if hasattr(item, 'name') else str(item)
            node_type = item.node_type if hasattr(item, 'node_type') else 'unknown'
            file_path = item.file_path if hasattr(item, 'file_path') else ''
            content = item.content[:200] if hasattr(item, 'content') else ''
            items_summary.append(f"- {name} ({node_type}) in {file_path}")
            if content:
                items_summary.append(f"  ```{content[:100]}...```")
        
        prompt = f"""{NAVIGATOR_SYSTEM_PROMPT}

{pm_context}

{extra_context}

## Search Query
{query}

## Found Code Items
{chr(10).join(items_summary)}

## Relationships
- Callers: {', '.join(relationships.get('callers', [])[:10]) or 'None found'}
- Callees: {', '.join(relationships.get('callees', [])[:10]) or 'None found'}
- Imports: {', '.join(relationships.get('imports', [])[:10]) or 'None found'}

Analyze these results:
1. Which items are most relevant to the query?
2. How do they relate to each other?
3. What patterns or dependencies do you see?
4. What should the Architect know before planning?

Be concise and technical.
"""
        
        try:
            return self.generate(prompt, max_tokens=1000)
        except Exception as e:
            return f"Analysis failed: {e}"
    
    def _suggest_files(
        self,
        items: List[Any],
        relationships: Dict[str, List[str]]
    ) -> List[str]:
        """Suggest files that may need modification."""
        files = set()
        
        for item in items[:10]:
            if hasattr(item, 'file_path') and item.file_path:
                files.add(item.file_path)
        
        return sorted(files)
    
    # ========== SPECIFIC NAVIGATION METHODS ==========
    
    def find_usages(self, name: str) -> NavigationResult:
        """Find all usages of a function/class/variable."""
        self.log(f"Finding usages of: {name}")
        
        # Search for the name
        items = self._search_code(name, limit=30)
        
        # Get callers specifically
        callers = self.facade.find_callers(name) if self.facade else []
        
        relationships = {
            "callers": [c.name for c in callers if hasattr(c, 'name')],
            "callees": [],
            "imports": []
        }
        
        return NavigationResult(
            query=f"usages of {name}",
            found_items=items,
            relationships=relationships,
            analysis=f"Found {len(callers)} callers of {name}",
            suggested_files=self._suggest_files(items, relationships)
        )
    
    def find_definition(self, name: str) -> NavigationResult:
        """Find the definition of a function/class."""
        self.log(f"Finding definition of: {name}")
        
        items = self._search_code(name, limit=10)
        
        # Filter to likely definitions (classes, functions with matching name)
        definitions = [
            i for i in items 
            if hasattr(i, 'name') and i.name == name
        ]
        
        return NavigationResult(
            query=f"definition of {name}",
            found_items=definitions or items[:3],
            relationships={},
            analysis=f"Found {len(definitions)} definitions of {name}",
            suggested_files=self._suggest_files(definitions, {})
        )
    
    def find_dependencies(self, file_path: str) -> NavigationResult:
        """Find all dependencies of a file."""
        self.log(f"Finding dependencies of: {file_path}")
        
        if not self.facade:
            return NavigationResult(
                query=f"dependencies of {file_path}",
                found_items=[],
                relationships={},
                analysis="Facade not available",
                suggested_files=[]
            )
        
        # Get imports
        imports = self.facade.find_imports(file_path)
        
        # Get importers (who imports this file)
        importers = self.facade.find_importers(file_path)
        
        relationships = {
            "imports": [imp.module for imp in imports],
            "imported_by": importers,
            "callers": [],
            "callees": []
        }
        
        return NavigationResult(
            query=f"dependencies of {file_path}",
            found_items=[],
            relationships=relationships,
            analysis=f"File imports {len(imports)} modules, imported by {len(importers)} files",
            suggested_files=[file_path] + importers[:5]
        )
    
    def get_call_chain(self, from_name: str, to_name: str) -> NavigationResult:
        """Find call path between two functions."""
        self.log(f"Finding call chain: {from_name} -> {to_name}")
        
        chain = []
        if self.facade:
            chain = self.facade.get_call_chain(from_name, to_name) or []
        
        return NavigationResult(
            query=f"call chain from {from_name} to {to_name}",
            found_items=[],
            relationships={"call_chain": chain},
            analysis=f"Call chain: {' -> '.join(chain)}" if chain else "No direct call chain found",
            suggested_files=[]
        )
