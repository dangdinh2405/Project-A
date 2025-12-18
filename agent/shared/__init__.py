"""
Shared context and types for multi-agent collaboration.
"""

from .context import SharedContext, Message, MessageType
from .types import (
    PMResult,
    NavigationResult,
    RefactoringPlan,
    PlanStep,
    CodeChange,
    QAResult,
    TestResult,
    LintError,
)

__all__ = [
    "SharedContext",
    "Message",
    "MessageType",
    "PMResult",
    "NavigationResult",
    "RefactoringPlan",
    "PlanStep",
    "CodeChange",
    "QAResult",
    "TestResult",
    "LintError",
]
