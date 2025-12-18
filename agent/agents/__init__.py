"""
Multi-Agent System for Code Intelligence.

Agents:
- PM: Requirements and PRD generation
- Navigator: Search and locate code
- Architect: Plan refactoring/implementation
- Engineer: Execute code changes
- QA: Verify and test
- Orchestrator: Workflow coordination
"""

from .base import BaseAgent
from .pm import PMAgent, PMResult
from .navigator import NavigatorAgent, NavigationResult
from .architect import ArchitectAgent, RefactoringPlan, PlanStep, StepType
from .engineer import EngineerAgent, EngineerResult, CodeChange, ChangeType
from .qa import QAAgent, QAResult, TestResult, LintError
from .orchestrator import Orchestrator, WorkflowType, WorkflowResult, create_orchestrator

__all__ = [
    "BaseAgent",
    "PMAgent",
    "PMResult",
    "NavigatorAgent",
    "NavigationResult",
    "ArchitectAgent",
    "RefactoringPlan",
    "PlanStep",
    "StepType",
    "EngineerAgent",
    "EngineerResult",
    "CodeChange",
    "ChangeType",
    "QAAgent",
    "QAResult",
    "TestResult",
    "LintError",
    "Orchestrator",
    "WorkflowType",
    "WorkflowResult",
    "create_orchestrator",
]
