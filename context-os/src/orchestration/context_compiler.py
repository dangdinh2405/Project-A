"""
Context Compiler - Assembles optimal context from multiple sources.

Combines retrieval results, summaries, and DNA into LLM-ready context.
"""

from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import SearchResult, QueryIntent, CodebaseDNA
from enhanced.budget_manager import (
    ContextBudgetManager, BudgetAllocation, ContentItem, ContentCategory
)


@dataclass
class CompiledContext:
    """Result of context compilation."""
    content: str  # Final formatted context
    token_count: int
    sections: Dict[str, str]  # Individual sections
    metadata: Dict[str, Any] = field(default_factory=dict)


class ContextCompiler:
    """
    Compiles context from multiple sources into LLM-ready format.
    
    Features:
    - Priority-based content selection
    - Budget-aware compilation
    - Template-based formatting
    - Section organization
    """
    
    # Context templates
    SYSTEM_TEMPLATE = """You are an expert code assistant analyzing the following codebase.
Use the provided context to answer questions accurately.
If you're not sure about something, say so rather than guessing.

Codebase Overview:
{codebase_dna}

---

Relevant Code and Context:
{relevant_context}
"""

    CODE_SECTION_TEMPLATE = """### {name}
**File:** `{file_path}` (lines {start_line}-{end_line})
```{language}
{content}
```
"""

    SUMMARY_SECTION_TEMPLATE = """### {title}
{content}
"""

    def __init__(self, budget_manager: Optional[ContextBudgetManager] = None):
        """
        Initialize the compiler.
        
        Args:
            budget_manager: Optional budget manager instance
        """
        self.budget_manager = budget_manager or ContextBudgetManager()
    
    def _format_code_result(self, result: SearchResult) -> str:
        """Format a search result as a code section."""
        # Detect language from file extension
        ext = Path(result.file_path).suffix.lower()
        language_map = {
            '.py': 'python',
            '.js': 'javascript',
            '.ts': 'typescript',
            '.go': 'go',
            '.java': 'java',
        }
        language = language_map.get(ext, '')
        
        return self.CODE_SECTION_TEMPLATE.format(
            name=result.name,
            file_path=result.file_path,
            start_line=result.start_line,
            end_line=result.end_line,
            language=language,
            content=result.content
        )
    
    def _format_dna(self, dna: CodebaseDNA) -> str:
        """Format codebase DNA as context."""
        parts = [
            f"**Architecture:** {dna.architecture_type}",
            f"**Languages:** {', '.join(f'{k} ({v*100:.0f}%)' for k, v in dna.languages.items())}",
        ]
        
        if dna.frameworks:
            parts.append(f"**Frameworks:** {', '.join(dna.frameworks)}")
        
        if dna.layers:
            parts.append(f"**Layers:** {', '.join(l.name for l in dna.layers)}")
        
        if dna.summary:
            parts.append(f"\n{dna.summary}")
        
        return "\n".join(parts)
    
    def compile(
        self,
        query: str,
        intent: QueryIntent,
        search_results: List[SearchResult],
        dna: Optional[CodebaseDNA] = None,
        summaries: Optional[Dict[str, str]] = None,
        conversation_history: Optional[List[Dict]] = None,
        traces: Optional[List[Any]] = None
    ) -> CompiledContext:
        """
        Compile context from multiple sources.
        
        Args:
            query: User query
            intent: Classified intent
            search_results: Relevant search results
            dna: Optional codebase DNA
            summaries: Optional hierarchical summaries
            conversation_history: Optional chat history
            traces: Optional runtime traces
            
        Returns:
            CompiledContext with formatted content
        """
        # Get budget allocation
        allocation = self.budget_manager.allocate(intent)
        
        # Build content items
        items: List[ContentItem] = []
        
        # Add codebase DNA
        if dna:
            dna_text = self._format_dna(dna)
            items.append(ContentItem(
                content=dna_text,
                category=ContentCategory.CODEBASE_DNA,
                priority=0.9,
                tokens=self.budget_manager.estimate_tokens(dna_text)
            ))
        
        # Add search results
        items.extend(
            self.budget_manager.search_results_to_items(search_results)
        )
        
        # Add summaries
        if summaries:
            for name, summary in summaries.items():
                items.append(ContentItem(
                    content=f"## {name}\n{summary}",
                    category=ContentCategory.SUMMARIES,
                    priority=0.6,
                    tokens=self.budget_manager.estimate_tokens(summary)
                ))
        
        # Add conversation history
        if conversation_history:
            history_text = self._format_history(conversation_history[-5:])
            items.append(ContentItem(
                content=history_text,
                category=ContentCategory.CONVERSATION,
                priority=0.7,
                tokens=self.budget_manager.estimate_tokens(history_text)
            ))
        
        # Add traces
        if traces:
            trace_text = self._format_traces(traces[:5])
            items.append(ContentItem(
                content=trace_text,
                category=ContentCategory.TRACES,
                priority=0.5,
                tokens=self.budget_manager.estimate_tokens(trace_text)
            ))
        
        # Select items within budget
        selected = self.budget_manager.optimize_selection(items, allocation)
        
        # Compile sections
        sections: Dict[str, str] = {}
        
        # DNA section
        dna_items = [i for i in selected if i.category == ContentCategory.CODEBASE_DNA]
        if dna_items:
            sections["codebase_dna"] = dna_items[0].content
        else:
            sections["codebase_dna"] = "No codebase overview available."
        
        # Relevant code section
        code_items = [i for i in selected if i.category == ContentCategory.RELEVANT_CODE]
        if code_items:
            sections["relevant_code"] = "\n\n".join(i.content for i in code_items)
        else:
            sections["relevant_code"] = "No relevant code found."
        
        # Summaries section
        summary_items = [i for i in selected if i.category == ContentCategory.SUMMARIES]
        if summary_items:
            sections["summaries"] = "\n\n".join(i.content for i in summary_items)
        
        # Traces section
        trace_items = [i for i in selected if i.category == ContentCategory.TRACES]
        if trace_items:
            sections["traces"] = "\n\n".join(i.content for i in trace_items)
        
        # Build final context
        relevant_parts = []
        if sections.get("relevant_code"):
            relevant_parts.append(sections["relevant_code"])
        if sections.get("summaries"):
            relevant_parts.append(f"\n## Related Summaries\n{sections['summaries']}")
        if sections.get("traces"):
            relevant_parts.append(f"\n## Runtime Traces\n{sections['traces']}")
        
        content = self.SYSTEM_TEMPLATE.format(
            codebase_dna=sections["codebase_dna"],
            relevant_context="\n".join(relevant_parts)
        )
        
        return CompiledContext(
            content=content,
            token_count=self.budget_manager.estimate_tokens(content),
            sections=sections,
            metadata={
                "intent": intent.value,
                "result_count": len(search_results),
                "selected_count": len(selected),
                "allocation": self.budget_manager.get_usage_stats(allocation)
            }
        )
    
    def _format_history(self, history: List[Dict]) -> str:
        """Format conversation history."""
        parts = ["## Previous Conversation"]
        
        for msg in history:
            role = msg.get("role", "user")
            content = msg.get("content", "")[:200]  # Truncate
            parts.append(f"\n**{role.capitalize()}:** {content}")
        
        return "\n".join(parts)
    
    def _format_traces(self, traces: List[Any]) -> str:
        """Format runtime traces."""
        parts = ["## Runtime Traces"]
        
        for trace in traces:
            if hasattr(trace, 'operation_name'):
                parts.append(f"\n- {trace.operation_name}: {trace.duration_ms:.2f}ms ({trace.status})")
        
        return "\n".join(parts)
    
    def compile_simple(
        self,
        query: str,
        search_results: List[SearchResult],
        max_results: int = 5
    ) -> str:
        """
        Simple compilation for quick use.
        
        Args:
            query: User query
            search_results: Search results
            max_results: Maximum results to include
            
        Returns:
            Formatted context string
        """
        parts = [f"Query: {query}\n\nRelevant Code:\n"]
        
        for result in search_results[:max_results]:
            parts.append(self._format_code_result(result))
        
        return "\n".join(parts)
