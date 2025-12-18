"""
Common types for multi-agent system.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from enum import Enum


# ========== PM TYPES ==========

@dataclass
class PMResult:
    """Result from PM Agent analysis."""
    task_summary: str
    requirements: List[str]
    acceptance_criteria: List[str]
    scope: str  # small/medium/large
    estimated_effort: str
    clarifications: List[str] = field(default_factory=list)
    related_features: List[str] = field(default_factory=list)
    
    def to_context(self) -> str:
        """Convert to context string for next agent."""
        parts = [
            "## Product Requirements Document",
            "",
            f"### Summary",
            self.task_summary,
            "",
            f"### Scope: {self.scope.upper()}",
            f"Estimated Effort: {self.estimated_effort}",
            "",
            "### Requirements",
        ]
        
        for i, req in enumerate(self.requirements, 1):
            parts.append(f"{i}. {req}")
        
        if self.acceptance_criteria:
            parts.append("")
            parts.append("### Acceptance Criteria")
            for ac in self.acceptance_criteria:
                parts.append(f"- [ ] {ac}")
        
        return "\n".join(parts)


# ========== NAVIGATION TYPES ==========

@dataclass
class NavigationResult:
    """Result from Navigator agent."""
    query: str
    found_items: List[Any]           # SearchResults
    relationships: Dict[str, List[str]]  # callers, callees, imports
    analysis: str                     # LLM analysis
    suggested_files: List[str]
    
    def to_context(self) -> str:
        """Convert to context string for next agent."""
        parts = [
            f"## Navigation Result for: {self.query}",
            "",
            f"### Found Items ({len(self.found_items)})",
        ]
        
        for item in self.found_items[:10]:
            parts.append(f"- {item.name} ({item.node_type}) in {item.file_path}")
        
        if self.relationships:
            parts.append("")
            parts.append("### Relationships")
            for rel_type, items in self.relationships.items():
                parts.append(f"- {rel_type}: {', '.join(items[:5])}")
        
        if self.analysis:
            parts.append("")
            parts.append("### Analysis")
            parts.append(self.analysis)
        
        return "\n".join(parts)


# ========== PLANNING TYPES ==========

class StepType(Enum):
    """Type of plan step."""
    CREATE_FILE = "create_file"
    MODIFY_FILE = "modify_file"
    DELETE_FILE = "delete_file"
    RUN_COMMAND = "run_command"
    RUN_TEST = "run_test"


@dataclass
class PlanStep:
    """A step in a refactoring plan."""
    order: int
    step_type: StepType
    description: str
    file_path: Optional[str] = None
    details: Optional[str] = None
    dependencies: List[int] = field(default_factory=list)  # Step orders
    
    def __str__(self) -> str:
        return f"Step {self.order}: {self.description}"


@dataclass
class RefactoringPlan:
    """Plan from Architect agent."""
    summary: str
    steps: List[PlanStep]
    affected_files: List[str]
    risks: List[str]
    estimated_complexity: str  # low, medium, high
    
    def to_context(self) -> str:
        """Convert to context string for Engineer."""
        parts = [
            f"## Refactoring Plan",
            "",
            f"**Summary**: {self.summary}",
            f"**Complexity**: {self.estimated_complexity}",
            "",
            "### Steps",
        ]
        
        for step in self.steps:
            parts.append(f"{step.order}. {step.description}")
            if step.file_path:
                parts.append(f"   File: {step.file_path}")
        
        if self.risks:
            parts.append("")
            parts.append("### Risks")
            for risk in self.risks:
                parts.append(f"- {risk}")
        
        return "\n".join(parts)


# ========== CODE CHANGE TYPES ==========

class ChangeType(Enum):
    """Type of code change."""
    CREATE = "create"
    MODIFY = "modify"
    DELETE = "delete"


@dataclass
class CodeChange:
    """A code change from Engineer agent."""
    file_path: str
    change_type: ChangeType
    description: str
    
    # For MODIFY
    search: Optional[str] = None      # Original content
    replace: Optional[str] = None     # New content
    line_range: Optional[Tuple[int, int]] = None
    
    # For CREATE
    new_content: Optional[str] = None
    
    # Tracking
    applied: bool = False
    error: Optional[str] = None
    
    def __str__(self) -> str:
        return f"{self.change_type.value.upper()}: {self.file_path}"


# ========== QA TYPES ==========

@dataclass
class TestResult:
    """Result of a single test."""
    test_name: str
    passed: bool
    duration: float
    error_message: Optional[str] = None
    stack_trace: Optional[str] = None


@dataclass
class LintError:
    """Lint error."""
    file_path: str
    line: int
    column: int
    rule: str
    message: str
    severity: str  # error, warning, info


@dataclass
class QAResult:
    """Result from QA agent."""
    passed: bool
    test_results: List[TestResult]
    lint_errors: List[LintError]
    suggestions: List[str]
    summary: str
    
    @property
    def failed_tests(self) -> List[TestResult]:
        return [t for t in self.test_results if not t.passed]
    
    @property
    def error_count(self) -> int:
        return len([e for e in self.lint_errors if e.severity == 'error'])
    
    def to_context(self) -> str:
        """Convert to context for retry."""
        parts = [
            f"## QA Result: {'PASSED ✅' if self.passed else 'FAILED ❌'}",
            "",
            self.summary,
        ]
        
        if self.failed_tests:
            parts.append("")
            parts.append("### Failed Tests")
            for t in self.failed_tests:
                parts.append(f"- {t.test_name}")
                if t.error_message:
                    parts.append(f"  Error: {t.error_message}")
        
        if self.lint_errors:
            parts.append("")
            parts.append("### Lint Errors")
            for e in self.lint_errors[:10]:
                parts.append(f"- {e.file_path}:{e.line} - {e.message}")
        
        if self.suggestions:
            parts.append("")
            parts.append("### Suggestions")
            for s in self.suggestions:
                parts.append(f"- {s}")
        
        return "\n".join(parts)
