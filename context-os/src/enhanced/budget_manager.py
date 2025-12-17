"""
Context Budget Manager - Optimal token allocation for context compilation.

Manages token budget across different context types using dynamic allocation.
"""

from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import QueryIntent, SearchResult
from config import get_settings


class ContentCategory(Enum):
    """Categories of content for budget allocation."""
    SYSTEM_PROMPT = "system_prompt"
    CODEBASE_DNA = "codebase_dna"
    RELEVANT_CODE = "relevant_code"
    EXAMPLES = "examples"
    TRACES = "traces"
    CONVERSATION = "conversation"
    SUMMARIES = "summaries"


@dataclass
class ContentItem:
    """A piece of content with metadata for budget allocation."""
    content: str
    category: ContentCategory
    priority: float  # 0.0 - 1.0, higher = more important
    tokens: int
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BudgetAllocation:
    """Token budget allocation result."""
    total_budget: int
    allocations: Dict[ContentCategory, int]
    used: Dict[ContentCategory, int] = field(default_factory=dict)
    
    @property
    def remaining(self) -> int:
        return self.total_budget - sum(self.used.values())
    
    def get_category_remaining(self, category: ContentCategory) -> int:
        allocated = self.allocations.get(category, 0)
        used = self.used.get(category, 0)
        return max(0, allocated - used)
    
    def use(self, category: ContentCategory, tokens: int) -> bool:
        """Try to use tokens from a category budget."""
        remaining = self.get_category_remaining(category)
        if tokens <= remaining:
            self.used[category] = self.used.get(category, 0) + tokens
            return True
        return False


# Default allocation strategies per intent
ALLOCATION_STRATEGIES = {
    QueryIntent.UNDERSTAND: {
        ContentCategory.SYSTEM_PROMPT: 0.05,
        ContentCategory.CODEBASE_DNA: 0.05,
        ContentCategory.RELEVANT_CODE: 0.60,
        ContentCategory.EXAMPLES: 0.15,
        ContentCategory.TRACES: 0.00,
        ContentCategory.CONVERSATION: 0.10,
        ContentCategory.SUMMARIES: 0.05,
    },
    QueryIntent.DEBUG: {
        ContentCategory.SYSTEM_PROMPT: 0.05,
        ContentCategory.CODEBASE_DNA: 0.05,
        ContentCategory.RELEVANT_CODE: 0.35,
        ContentCategory.EXAMPLES: 0.05,
        ContentCategory.TRACES: 0.35,
        ContentCategory.CONVERSATION: 0.10,
        ContentCategory.SUMMARIES: 0.05,
    },
    QueryIntent.NAVIGATE: {
        ContentCategory.SYSTEM_PROMPT: 0.05,
        ContentCategory.CODEBASE_DNA: 0.10,
        ContentCategory.RELEVANT_CODE: 0.60,
        ContentCategory.EXAMPLES: 0.05,
        ContentCategory.TRACES: 0.00,
        ContentCategory.CONVERSATION: 0.10,
        ContentCategory.SUMMARIES: 0.10,
    },
    QueryIntent.REFACTOR: {
        ContentCategory.SYSTEM_PROMPT: 0.05,
        ContentCategory.CODEBASE_DNA: 0.15,
        ContentCategory.RELEVANT_CODE: 0.45,
        ContentCategory.EXAMPLES: 0.20,
        ContentCategory.TRACES: 0.00,
        ContentCategory.CONVERSATION: 0.10,
        ContentCategory.SUMMARIES: 0.05,
    },
    QueryIntent.SECURITY: {
        ContentCategory.SYSTEM_PROMPT: 0.05,
        ContentCategory.CODEBASE_DNA: 0.10,
        ContentCategory.RELEVANT_CODE: 0.55,
        ContentCategory.EXAMPLES: 0.15,
        ContentCategory.TRACES: 0.05,
        ContentCategory.CONVERSATION: 0.05,
        ContentCategory.SUMMARIES: 0.05,
    },
    QueryIntent.GENERAL: {
        ContentCategory.SYSTEM_PROMPT: 0.05,
        ContentCategory.CODEBASE_DNA: 0.10,
        ContentCategory.RELEVANT_CODE: 0.50,
        ContentCategory.EXAMPLES: 0.15,
        ContentCategory.TRACES: 0.05,
        ContentCategory.CONVERSATION: 0.10,
        ContentCategory.SUMMARIES: 0.05,
    },
}


class ContextBudgetManager:
    """
    Manages token budget allocation for context compilation.
    
    Features:
    - Dynamic allocation based on query intent
    - Priority-based content selection (knapsack optimization)
    - Lossy compression via summarization when needed
    """
    
    # Approximate tokens per character (for estimation)
    CHARS_PER_TOKEN = 4
    
    def __init__(self, total_budget: Optional[int] = None):
        """
        Initialize the budget manager.
        
        Args:
            total_budget: Total token budget (default from config)
        """
        settings = get_settings()
        self.total_budget = total_budget or settings.max_context_tokens
        self._summarizer = None
    
    def estimate_tokens(self, text: str) -> int:
        """Estimate token count for text."""
        return len(text) // self.CHARS_PER_TOKEN
    
    def allocate(self, intent: QueryIntent) -> BudgetAllocation:
        """
        Create budget allocation based on query intent.
        
        Args:
            intent: The classified query intent
            
        Returns:
            BudgetAllocation with category-wise budgets
        """
        strategy = ALLOCATION_STRATEGIES.get(intent, ALLOCATION_STRATEGIES[QueryIntent.GENERAL])
        
        allocations = {
            category: int(self.total_budget * ratio)
            for category, ratio in strategy.items()
        }
        
        return BudgetAllocation(
            total_budget=self.total_budget,
            allocations=allocations
        )
    
    def optimize_selection(
        self,
        items: List[ContentItem],
        allocation: BudgetAllocation
    ) -> List[ContentItem]:
        """
        Select items to maximize value within budget (knapsack optimization).
        
        Uses a greedy approximation based on value/weight ratio.
        
        Args:
            items: List of content items
            allocation: Budget allocation
            
        Returns:
            Selected items that fit within budget
        """
        # Group items by category
        by_category: Dict[ContentCategory, List[ContentItem]] = {}
        for item in items:
            if item.category not in by_category:
                by_category[item.category] = []
            by_category[item.category].append(item)
        
        selected = []
        
        # For each category, select items by priority within budget
        for category, cat_items in by_category.items():
            category_budget = allocation.allocations.get(category, 0)
            
            # Sort by priority (descending)
            sorted_items = sorted(cat_items, key=lambda x: x.priority, reverse=True)
            
            used = 0
            for item in sorted_items:
                if used + item.tokens <= category_budget:
                    selected.append(item)
                    used += item.tokens
                    allocation.use(category, item.tokens)
        
        return selected
    
    def greedy_select(
        self,
        items: List[ContentItem],
        budget: int
    ) -> List[ContentItem]:
        """
        Simple greedy selection ignoring categories.
        
        Args:
            items: Content items to select from
            budget: Total token budget
            
        Returns:
            Selected items
        """
        # Sort by value/weight ratio (priority / tokens)
        sorted_items = sorted(
            items,
            key=lambda x: x.priority / max(x.tokens, 1),
            reverse=True
        )
        
        selected = []
        used = 0
        
        for item in sorted_items:
            if used + item.tokens <= budget:
                selected.append(item)
                used += item.tokens
        
        return selected
    
    def truncate_content(self, content: str, max_tokens: int) -> str:
        """
        Truncate content to fit within token limit.
        
        Args:
            content: Original content
            max_tokens: Maximum tokens
            
        Returns:
            Truncated content
        """
        max_chars = max_tokens * self.CHARS_PER_TOKEN
        
        if len(content) <= max_chars:
            return content
        
        # Try to truncate at a natural boundary
        truncated = content[:max_chars]
        
        # Find last newline
        last_newline = truncated.rfind('\n')
        if last_newline > max_chars * 0.8:
            truncated = truncated[:last_newline]
        
        return truncated + "\n... [truncated]"
    
    def compress_with_summary(
        self,
        content: str,
        target_tokens: int,
        summarizer: Optional[Any] = None
    ) -> str:
        """
        Compress content by summarizing it.
        
        Args:
            content: Content to compress
            target_tokens: Target token count
            summarizer: Optional summarizer instance
            
        Returns:
            Summarized content
        """
        current_tokens = self.estimate_tokens(content)
        
        if current_tokens <= target_tokens:
            return content
        
        # If no summarizer, just truncate
        if not summarizer:
            return self.truncate_content(content, target_tokens)
        
        # Use summarizer (assumed to have summarize method)
        try:
            summary = summarizer.summarize(
                content,
                max_length=target_tokens * self.CHARS_PER_TOKEN
            )
            return summary
        except Exception:
            return self.truncate_content(content, target_tokens)
    
    def search_results_to_items(
        self,
        results: List[SearchResult],
        base_priority: float = 0.8
    ) -> List[ContentItem]:
        """
        Convert search results to content items.
        
        Args:
            results: Search results
            base_priority: Base priority for results
            
        Returns:
            List of ContentItem
        """
        items = []
        
        for i, result in enumerate(results):
            # Priority decays with rank
            priority = base_priority * (0.95 ** i)
            
            content = f"# {result.name} ({result.file_path}:{result.start_line})\n{result.content}"
            
            items.append(ContentItem(
                content=content,
                category=ContentCategory.RELEVANT_CODE,
                priority=min(priority * result.score, 1.0),
                tokens=self.estimate_tokens(content),
                metadata={
                    "node_id": result.node_id,
                    "score": result.score,
                    "file_path": result.file_path
                }
            ))
        
        return items
    
    def compile_context(
        self,
        allocation: BudgetAllocation,
        selected_items: List[ContentItem]
    ) -> str:
        """
        Compile selected items into final context string.
        
        Args:
            allocation: Budget allocation used
            selected_items: Items selected within budget
            
        Returns:
            Formatted context string
        """
        # Group by category
        by_category: Dict[ContentCategory, List[ContentItem]] = {}
        for item in selected_items:
            if item.category not in by_category:
                by_category[item.category] = []
            by_category[item.category].append(item)
        
        parts = []
        
        # Add sections in logical order
        section_order = [
            ContentCategory.CODEBASE_DNA,
            ContentCategory.SUMMARIES,
            ContentCategory.RELEVANT_CODE,
            ContentCategory.EXAMPLES,
            ContentCategory.TRACES,
            ContentCategory.CONVERSATION,
        ]
        
        for category in section_order:
            if category in by_category:
                items = by_category[category]
                
                # Sort by priority within category
                items.sort(key=lambda x: x.priority, reverse=True)
                
                for item in items:
                    parts.append(item.content)
        
        return "\n\n---\n\n".join(parts)
    
    def get_usage_stats(self, allocation: BudgetAllocation) -> Dict[str, Any]:
        """Get usage statistics for an allocation."""
        stats = {
            "total_budget": allocation.total_budget,
            "total_used": sum(allocation.used.values()),
            "remaining": allocation.remaining,
            "utilization_pct": sum(allocation.used.values()) / allocation.total_budget * 100,
            "by_category": {}
        }
        
        for category in ContentCategory:
            allocated = allocation.allocations.get(category, 0)
            used = allocation.used.get(category, 0)
            stats["by_category"][category.value] = {
                "allocated": allocated,
                "used": used,
                "remaining": allocated - used,
                "utilization_pct": (used / allocated * 100) if allocated > 0 else 0
            }
        
        return stats
