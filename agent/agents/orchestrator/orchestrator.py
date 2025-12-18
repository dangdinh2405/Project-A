"""
Agent Orchestrator - Workflow Coordination.

Coordinates multi-agent workflows:
- PM → Navigator → Architect → Engineer → QA
- Error handling and retry logic
- Workflow state management
"""

from dataclasses import dataclass, field
from typing import List, Optional, Any, Dict, Callable
from enum import Enum
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).parent.parent))
from agents.pm import PMAgent, PMResult
from agents.navigator import NavigatorAgent, NavigationResult  
from agents.architect import ArchitectAgent, RefactoringPlan
from agents.engineer import EngineerAgent, EngineerResult
from agents.qa import QAAgent, QAResult


class WorkflowType(Enum):
    """Type of workflow."""
    FEATURE_IMPLEMENT = "feature_implement"  # PM → Navigator → Architect → Engineer → QA
    CODE_REFACTOR = "code_refactor"          # Navigator → Architect → Engineer → QA
    BUG_FIX = "bug_fix"                      # Navigator → Engineer → QA
    CODE_REVIEW = "code_review"              # Navigator → QA


class WorkflowStatus(Enum):
    """Status of workflow execution."""
    PENDING = "pending"
    RUNNING = "running"
    WAITING_USER = "waiting_user"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class WorkflowStep:
    """A step in the workflow."""
    agent_name: str
    status: WorkflowStatus = WorkflowStatus.PENDING
    result: Optional[Any] = None
    error: Optional[str] = None
    duration: float = 0.0
    
    def __str__(self) -> str:
        icons = {
            WorkflowStatus.PENDING: "⏳",
            WorkflowStatus.RUNNING: "🔄",
            WorkflowStatus.WAITING_USER: "⏸️",
            WorkflowStatus.COMPLETED: "✅",
            WorkflowStatus.FAILED: "❌"
        }
        return f"{icons[self.status]} {self.agent_name}"


@dataclass
class WorkflowResult:
    """Result of workflow execution."""
    workflow_type: WorkflowType
    steps: List[WorkflowStep]
    success: bool
    final_result: Optional[Any] = None
    total_duration: float = 0.0
    retry_count: int = 0
    
    def to_context(self) -> str:
        """Convert to summary string."""
        parts = [
            f"## Workflow: {self.workflow_type.value}",
            f"Status: {'SUCCESS ✅' if self.success else 'FAILED ❌'}",
            f"Duration: {self.total_duration:.1f}s",
            f"Retries: {self.retry_count}",
            "",
            "### Steps"
        ]
        
        for step in self.steps:
            parts.append(str(step))
            if step.error:
                parts.append(f"   Error: {step.error}")
        
        return "\n".join(parts)


# Workflow definitions
WORKFLOWS = {
    WorkflowType.FEATURE_IMPLEMENT: ["pm", "navigator", "architect", "engineer", "qa"],
    WorkflowType.CODE_REFACTOR: ["navigator", "architect", "engineer", "qa"],
    WorkflowType.BUG_FIX: ["navigator", "engineer", "qa"],
    WorkflowType.CODE_REVIEW: ["navigator", "qa"],
}


class Orchestrator:
    """
    Agent Orchestrator for workflow coordination.
    
    Manages multi-agent workflows:
    - Sequential execution of agents
    - Context passing between agents
    - Error handling and retry
    - Human-in-the-loop checkpoints
    
    Example:
        from facade import ContextOSFacade
        from shared import SharedContext
        
        facade = ContextOSFacade("./my_project")
        shared = SharedContext()
        
        orchestrator = Orchestrator(facade=facade, shared=shared)
        
        # Run feature implementation
        result = orchestrator.run(
            "Add user authentication with JWT",
            workflow_type=WorkflowType.FEATURE_IMPLEMENT
        )
    """
    
    def __init__(
        self,
        facade: Any = None,
        shared: Any = None,
        llm: Any = None,
        verbose: bool = True,
        max_retries: int = 2,
        approval_callback: Optional[Callable[[str, Any], bool]] = None
    ):
        self.facade = facade
        self.shared = shared
        self.llm = llm
        self.verbose = verbose
        self.max_retries = max_retries
        self.approval_callback = approval_callback
        
        # Initialize agents
        self.agents = self._init_agents()
    
    def _init_agents(self) -> Dict[str, Any]:
        """Initialize all agents."""
        return {
            "pm": PMAgent(
                facade=self.facade,
                shared=self.shared,
                llm=self.llm,
                verbose=self.verbose
            ),
            "navigator": NavigatorAgent(
                facade=self.facade,
                shared=self.shared,
                llm=self.llm,
                verbose=self.verbose
            ),
            "architect": ArchitectAgent(
                facade=self.facade,
                shared=self.shared,
                llm=self.llm,
                verbose=self.verbose
            ),
            "engineer": EngineerAgent(
                facade=self.facade,
                shared=self.shared,
                llm=self.llm,
                verbose=self.verbose,
                dry_run=False
            ),
            "qa": QAAgent(
                facade=self.facade,
                shared=self.shared,
                llm=self.llm,
                verbose=self.verbose
            )
        }
    
    def run(
        self,
        task: str,
        workflow_type: WorkflowType = WorkflowType.FEATURE_IMPLEMENT,
        require_approval: bool = True
    ) -> WorkflowResult:
        """
        Execute a workflow.
        
        Args:
            task: The task description
            workflow_type: Type of workflow to run
            require_approval: Require approval at checkpoints
            
        Returns:
            WorkflowResult with all step results
        """
        self.log(f"Starting workflow: {workflow_type.value}")
        self.log(f"Task: {task}")
        
        agent_names = WORKFLOWS[workflow_type]
        steps = [WorkflowStep(agent_name=name) for name in agent_names]
        
        start_time = time.time()
        retry_count = 0
        
        # Execute workflow
        for i, step in enumerate(steps):
            step.status = WorkflowStatus.RUNNING
            step_start = time.time()
            
            try:
                # Get agent
                agent = self.agents[step.agent_name]
                
                # Execute step
                result = self._execute_step(step.agent_name, agent, task, i == 0)
                
                step.result = result
                step.status = WorkflowStatus.COMPLETED
                step.duration = time.time() - step_start
                
                # Check for approval points
                if require_approval and step.agent_name in ["architect"]:
                    if not self._request_approval(step.agent_name, result):
                        step.status = WorkflowStatus.WAITING_USER
                        self.log(f"Waiting for approval at {step.agent_name}")
                        # In real implementation, would pause here
                
                # Handle QA failures
                if step.agent_name == "qa" and not result.passed:
                    if retry_count < self.max_retries:
                        self.log("QA failed, retrying engineer...")
                        retry_count += 1
                        
                        # Re-run engineer with QA feedback
                        engineer_step = next(s for s in steps if s.agent_name == "engineer")
                        engineer_step.status = WorkflowStatus.RUNNING
                        
                        engineer_result = self._retry_with_feedback(result)
                        engineer_step.result = engineer_result
                        
                        # Re-run QA
                        step.status = WorkflowStatus.RUNNING
                        result = self.agents["qa"].run()
                        step.result = result
                        step.status = WorkflowStatus.COMPLETED if result.passed else WorkflowStatus.FAILED
                        
            except Exception as e:
                step.status = WorkflowStatus.FAILED
                step.error = str(e)
                step.duration = time.time() - step_start
                self.log(f"Step {step.agent_name} failed: {e}")
                break
        
        # Determine overall success
        success = all(s.status == WorkflowStatus.COMPLETED for s in steps)
        if steps and steps[-1].agent_name == "qa":
            success = success and (steps[-1].result is None or steps[-1].result.passed)
        
        total_duration = time.time() - start_time
        
        result = WorkflowResult(
            workflow_type=workflow_type,
            steps=steps,
            success=success,
            final_result=steps[-1].result if steps else None,
            total_duration=total_duration,
            retry_count=retry_count
        )
        
        self.log(f"Workflow complete: {'SUCCESS' if success else 'FAILED'}")
        
        return result
    
    def _execute_step(
        self,
        agent_name: str,
        agent: Any,
        task: str,
        is_first: bool
    ) -> Any:
        """Execute a single workflow step."""
        self.log(f"Executing: {agent_name}")
        
        if agent_name == "pm":
            return agent.run(task)
        
        elif agent_name == "navigator":
            # Use task or PM requirements
            query = task
            if self.shared and self.shared.has("pm_result"):
                pm_result = self.shared.get("pm_result")
                query = pm_result.task_summary
            return agent.run(query)
        
        elif agent_name == "architect":
            return agent.run()
        
        elif agent_name == "engineer":
            return agent.run()
        
        elif agent_name == "qa":
            return agent.run()
        
        else:
            raise ValueError(f"Unknown agent: {agent_name}")
    
    def _request_approval(self, checkpoint: str, result: Any) -> bool:
        """Request user approval at checkpoint."""
        if self.approval_callback:
            return self.approval_callback(checkpoint, result)
        
        # Default: auto-approve
        return True
    
    def _retry_with_feedback(self, qa_result: QAResult) -> EngineerResult:
        """Retry engineer with QA feedback."""
        self.log("Retrying engineer with QA feedback...")
        
        engineer = self.agents["engineer"]
        
        # Add QA context to shared
        if self.shared:
            self.shared.set("qa_feedback", qa_result)
        
        # Run engineer again
        return engineer.run()
    
    def log(self, message: str):
        """Print log message."""
        if self.verbose:
            print(f"[Orchestrator] {message}")
    
    # ========== CONVENIENCE METHODS ==========
    
    def implement_feature(self, task: str) -> WorkflowResult:
        """Implement a new feature."""
        return self.run(task, WorkflowType.FEATURE_IMPLEMENT)
    
    def refactor_code(self, task: str) -> WorkflowResult:
        """Refactor existing code."""
        return self.run(task, WorkflowType.CODE_REFACTOR)
    
    def fix_bug(self, task: str) -> WorkflowResult:
        """Fix a bug."""
        return self.run(task, WorkflowType.BUG_FIX)
    
    def review_code(self, task: str) -> WorkflowResult:
        """Review code quality."""
        return self.run(task, WorkflowType.CODE_REVIEW)
    
    def get_status(self) -> Dict[str, Any]:
        """Get orchestrator status."""
        return {
            "agents": list(self.agents.keys()),
            "facade": self.facade is not None,
            "shared": self.shared is not None,
            "max_retries": self.max_retries
        }


def create_orchestrator(
    codebase_path: str,
    **kwargs
) -> Orchestrator:
    """
    Factory function to create an orchestrator.
    
    Args:
        codebase_path: Path to codebase
        **kwargs: Additional orchestrator options
        
    Returns:
        Configured Orchestrator instance
    """
    # Import here to avoid circular imports
    sys.path.insert(0, str(Path(__file__).parent.parent.parent / "facade"))
    from facade import ContextOSFacade
    from shared import SharedContext
    
    facade = ContextOSFacade(codebase_path)
    shared = SharedContext()
    
    return Orchestrator(facade=facade, shared=shared, **kwargs)
