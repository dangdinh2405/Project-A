"""
Architect Agent - Planning and Design.

Creates refactoring and implementation plans based on:
- PM requirements
- Navigator search results
- Codebase context
"""

from dataclasses import dataclass, field
from typing import List, Optional, Any, Dict
from enum import Enum
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from agents.base import BaseAgent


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
    
    def __str__(self) -> str:
        type_icon = {
            StepType.CREATE_FILE: "📄",
            StepType.MODIFY_FILE: "✏️",
            StepType.DELETE_FILE: "🗑️",
            StepType.RUN_COMMAND: "⚙️",
            StepType.RUN_TEST: "🧪"
        }
        icon = type_icon.get(self.step_type, "•")
        return f"{icon} Step {self.order}: {self.description}"


@dataclass
class RefactoringPlan:
    """Plan from Architect Agent."""
    summary: str
    steps: List[PlanStep]
    affected_files: List[str]
    new_files: List[str]
    risks: List[str]
    complexity: str  # low, medium, high
    
    def to_context(self) -> str:
        """Convert to context string for Engineer."""
        parts = [
            "## Refactoring Plan",
            "",
            f"**Summary**: {self.summary}",
            f"**Complexity**: {self.complexity.upper()}",
            "",
            "### Steps",
        ]
        
        for step in self.steps:
            parts.append(str(step))
            if step.file_path:
                parts.append(f"   File: `{step.file_path}`")
            if step.details:
                parts.append(f"   Details: {step.details[:200]}")
        
        if self.affected_files:
            parts.append("")
            parts.append("### Files to Modify")
            for f in self.affected_files:
                parts.append(f"- `{f}`")
        
        if self.new_files:
            parts.append("")
            parts.append("### New Files")
            for f in self.new_files:
                parts.append(f"- `{f}`")
        
        if self.risks:
            parts.append("")
            parts.append("### Risks")
            for r in self.risks:
                parts.append(f"- ⚠️ {r}")
        
        return "\n".join(parts)


ARCHITECT_SYSTEM_PROMPT = """You are an Architect Agent specialized in software design and planning.

Your role is to:
1. Analyze requirements and navigation results
2. Design a step-by-step implementation/refactoring plan
3. Identify files that need to be created or modified
4. Highlight risks and dependencies
5. Estimate complexity

When creating a plan:
- Be specific about what changes are needed
- Order steps logically (dependencies first)
- Consider testing requirements
- Think about backward compatibility

Output format (use exactly this structure):
SUMMARY: One paragraph summary of the plan

COMPLEXITY: low/medium/high

STEPS:
1. [CREATE|MODIFY|DELETE|COMMAND|TEST] description
   FILE: path/to/file (if applicable)
   DETAILS: specific changes needed

AFFECTED_FILES:
- file1.py
- file2.py

NEW_FILES:
- new_file.py

RISKS:
- Risk 1
- Risk 2
"""


class ArchitectAgent(BaseAgent):
    """
    Architect Agent for planning and design.
    
    Uses PM requirements and Navigator results to create
    detailed implementation/refactoring plans.
    
    Example:
        architect = ArchitectAgent(facade=facade, shared=shared)
        
        # After PM and Navigator have run:
        plan = architect.run()
        
        # Or with explicit input:
        plan = architect.run(requirements=["Add auth"], nav_result=nav)
    """
    
    def __init__(
        self,
        facade: Any = None,
        shared: Any = None,
        llm: Any = None,
        verbose: bool = True
    ):
        super().__init__(
            name="architect",
            facade=facade,
            shared=shared,
            llm=llm,
            verbose=verbose
        )
    
    def run(
        self,
        requirements: Optional[List[str]] = None,
        nav_result: Optional[Any] = None,
        task_description: Optional[str] = None
    ) -> RefactoringPlan:
        """
        Create implementation/refactoring plan.
        
        Args:
            requirements: List of requirements (from PM or direct)
            nav_result: Navigation result (from Navigator or direct)
            task_description: Override task description
            
        Returns:
            RefactoringPlan with steps and details
        """
        self.log("Creating implementation plan...")
        
        # Get context from shared if not provided
        pm_context = ""
        nav_context = ""
        
        if self.shared:
            if self.shared.has("pm_result") and not requirements:
                pm_result = self.shared.get("pm_result")
                pm_context = pm_result.to_context()
                requirements = pm_result.requirements
                task_description = task_description or pm_result.task_summary
            
            if self.shared.has_navigation_result() and not nav_result:
                nav_result = self.shared.get_navigation_result()
                nav_context = nav_result.to_context()
        
        # Get additional codebase context
        codebase_context = self._get_codebase_context(task_description or "")
        
        # Build prompt
        prompt = self._build_prompt(
            pm_context, nav_context, codebase_context,
            requirements or [], task_description or ""
        )
        
        # Generate plan
        response = self.generate(prompt, max_tokens=2500)
        
        # Parse response
        plan = self._parse_response(response)
        
        # Store in shared context
        if self.shared:
            self.shared.set_plan(plan)
        
        self.log(f"Plan created: {len(plan.steps)} steps, complexity: {plan.complexity}")
        
        return plan
    
    def _get_codebase_context(self, task: str) -> str:
        """Get relevant codebase context."""
        if not self.facade:
            return ""
        
        parts = []
        
        # Project structure
        try:
            tree = self.facade.get_codebase_tree(depth=2)
            parts.append("### Project Structure")
            parts.append(f"```\n{tree}\n```")
        except Exception:
            pass
        
        # Compile context for architect
        try:
            context = self.facade.compile_context(task, "architect", budget=4000)
            if context.content:
                parts.append("")
                parts.append(context.content)
        except Exception:
            pass
        
        return "\n".join(parts)
    
    def _build_prompt(
        self,
        pm_context: str,
        nav_context: str,
        codebase_context: str,
        requirements: List[str],
        task: str
    ) -> str:
        """Build the prompt for plan generation."""
        req_text = "\n".join(f"- {r}" for r in requirements) if requirements else "No specific requirements"
        
        return f"""{ARCHITECT_SYSTEM_PROMPT}

## Task
{task or "Create implementation plan based on requirements"}

## Requirements
{req_text}

{pm_context}

{nav_context}

{codebase_context}

Create a detailed implementation plan. Use the exact output format specified.
Be specific about:
1. Which files to create/modify/delete
2. What changes to make in each file
3. Order of steps (dependencies first)
4. Risks and considerations
"""
    
    def _parse_response(self, response: str) -> RefactoringPlan:
        """Parse LLM response into RefactoringPlan."""
        lines = response.split('\n')
        
        summary = ""
        complexity = "medium"
        steps = []
        affected_files = []
        new_files = []
        risks = []
        
        current_section = None
        current_step = None
        step_order = 0
        
        for line in lines:
            line_stripped = line.strip()
            
            # Detect sections
            if line_stripped.upper().startswith("SUMMARY"):
                current_section = "summary"
                # Get inline content
                if ":" in line_stripped:
                    summary = line_stripped.split(":", 1)[1].strip()
                continue
            elif line_stripped.upper().startswith("COMPLEXITY"):
                current_section = "complexity"
                if "low" in line_stripped.lower():
                    complexity = "low"
                elif "high" in line_stripped.lower():
                    complexity = "high"
                continue
            elif line_stripped.upper().startswith("STEP"):
                current_section = "steps"
                continue
            elif line_stripped.upper().startswith("AFFECTED"):
                current_section = "affected"
                continue
            elif line_stripped.upper().startswith("NEW_FILE") or line_stripped.upper().startswith("NEW FILE"):
                current_section = "new_files"
                continue
            elif line_stripped.upper().startswith("RISK"):
                current_section = "risks"
                continue
            
            if not line_stripped:
                continue
            
            # Parse content based on section
            if current_section == "summary":
                summary += " " + line_stripped
            
            elif current_section == "steps":
                # Check for step pattern: number. [TYPE] description or [TYPE] description
                if line_stripped[0].isdigit() or line_stripped.startswith("["):
                    step_order += 1
                    step_type = StepType.MODIFY_FILE
                    description = line_stripped
                    
                    # Detect step type
                    upper = line_stripped.upper()
                    if "CREATE" in upper:
                        step_type = StepType.CREATE_FILE
                    elif "DELETE" in upper:
                        step_type = StepType.DELETE_FILE
                    elif "COMMAND" in upper or "RUN" in upper:
                        step_type = StepType.RUN_COMMAND
                    elif "TEST" in upper:
                        step_type = StepType.RUN_TEST
                    
                    # Clean description
                    description = description.lstrip('0123456789.-) []')
                    for keyword in ['CREATE', 'MODIFY', 'DELETE', 'COMMAND', 'TEST', 'FILE']:
                        description = description.replace(f'[{keyword}]', '').strip()
                    
                    current_step = PlanStep(
                        order=step_order,
                        step_type=step_type,
                        description=description
                    )
                    steps.append(current_step)
                
                elif current_step:
                    # Check for FILE: or DETAILS:
                    if line_stripped.upper().startswith("FILE:"):
                        current_step.file_path = line_stripped[5:].strip()
                    elif line_stripped.upper().startswith("DETAILS:"):
                        current_step.details = line_stripped[8:].strip()
            
            elif current_section == "affected":
                clean = line_stripped.lstrip('- •')
                if clean:
                    affected_files.append(clean)
            
            elif current_section == "new_files":
                clean = line_stripped.lstrip('- •')
                if clean:
                    new_files.append(clean)
            
            elif current_section == "risks":
                clean = line_stripped.lstrip('- •⚠️')
                if clean:
                    risks.append(clean)
        
        return RefactoringPlan(
            summary=summary.strip() or "Implementation plan",
            steps=steps or [PlanStep(1, StepType.MODIFY_FILE, "Review and implement changes")],
            affected_files=affected_files,
            new_files=new_files,
            risks=risks,
            complexity=complexity
        )
    
    def refine_plan(
        self,
        plan: RefactoringPlan,
        feedback: str
    ) -> RefactoringPlan:
        """Refine plan based on feedback."""
        self.log("Refining plan based on feedback...")
        
        prompt = f"""{ARCHITECT_SYSTEM_PROMPT}

## Current Plan
{plan.to_context()}

## Feedback
{feedback}

Please refine the plan based on the feedback. Keep the same output format.
"""
        
        response = self.generate(prompt, max_tokens=2500)
        return self._parse_response(response)
