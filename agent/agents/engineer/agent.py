"""
Engineer Agent - Code Execution.

Executes code changes based on Architect plans:
- Create new files
- Modify existing files
- Apply search/replace operations
- Track changes for rollback
"""

from dataclasses import dataclass, field
from typing import List, Optional, Any, Dict, Tuple
from enum import Enum
from pathlib import Path
import sys
import re

sys.path.insert(0, str(Path(__file__).parent.parent))
from agents.base import BaseAgent


class ChangeType(Enum):
    """Type of code change."""
    CREATE = "create"
    MODIFY = "modify"
    DELETE = "delete"


@dataclass
class CodeChange:
    """A code change to apply."""
    file_path: str
    change_type: ChangeType
    description: str
    
    # For MODIFY
    search: Optional[str] = None
    replace: Optional[str] = None
    line_range: Optional[Tuple[int, int]] = None
    
    # For CREATE
    new_content: Optional[str] = None
    
    # Status
    applied: bool = False
    error: Optional[str] = None
    original_content: Optional[str] = None  # For rollback
    
    def __str__(self) -> str:
        status = "✅" if self.applied else ("❌" if self.error else "⏳")
        return f"{status} {self.change_type.value.upper()}: {self.file_path}"


@dataclass
class EngineerResult:
    """Result from Engineer Agent."""
    plan_summary: str
    changes: List[CodeChange]
    success: bool
    files_modified: List[str]
    files_created: List[str]
    errors: List[str]
    
    def to_context(self) -> str:
        """Convert to context string."""
        parts = [
            "## Engineer Result",
            "",
            f"**Status**: {'SUCCESS ✅' if self.success else 'FAILED ❌'}",
            "",
            "### Changes Applied",
        ]
        
        for change in self.changes:
            parts.append(str(change))
            if change.error:
                parts.append(f"   Error: {change.error}")
        
        if self.files_created:
            parts.append("")
            parts.append("### Files Created")
            for f in self.files_created:
                parts.append(f"- `{f}`")
        
        if self.files_modified:
            parts.append("")
            parts.append("### Files Modified")
            for f in self.files_modified:
                parts.append(f"- `{f}`")
        
        if self.errors:
            parts.append("")
            parts.append("### Errors")
            for e in self.errors:
                parts.append(f"- ❌ {e}")
        
        return "\n".join(parts)


ENGINEER_SYSTEM_PROMPT = """You are an Engineer Agent specialized in writing and modifying code.

Your role is to:
1. Generate code based on requirements and plans
2. Apply changes to existing files
3. Create new files when needed
4. Follow best practices and coding standards

When generating code:
- Be precise and complete
- Include necessary imports
- Follow existing code style
- Add appropriate comments
- Handle edge cases

Output format for modifications:
For each change, provide:
CHANGE: description
FILE: path/to/file
TYPE: CREATE | MODIFY
SEARCH: (for MODIFY only)
```
exact code to find
```
REPLACE:
```
new code to insert
```
---

For new files:
CHANGE: description
FILE: path/to/new_file.py
TYPE: CREATE
CONTENT:
```python
# Complete file content
```
---
"""


class EngineerAgent(BaseAgent):
    """
    Engineer Agent for code execution.
    
    Executes Architect plans by:
    - Generating code changes
    - Applying modifications
    - Creating new files
    - Tracking changes for rollback
    
    Example:
        engineer = EngineerAgent(facade=facade, shared=shared)
        
        # After Architect has created a plan:
        result = engineer.run()
        
        # Or execute specific step:
        result = engineer.execute_step(plan.steps[0])
    """
    
    def __init__(
        self,
        facade: Any = None,
        shared: Any = None,
        llm: Any = None,
        verbose: bool = True,
        dry_run: bool = False
    ):
        super().__init__(
            name="engineer",
            facade=facade,
            shared=shared,
            llm=llm,
            verbose=verbose
        )
        self.dry_run = dry_run
        self._applied_changes: List[CodeChange] = []
    
    def run(
        self,
        plan: Optional[Any] = None,
        apply_changes: bool = True
    ) -> EngineerResult:
        """
        Execute the implementation plan.
        
        Args:
            plan: RefactoringPlan (from Architect or shared context)
            apply_changes: Actually apply changes (False for preview)
            
        Returns:
            EngineerResult with applied changes
        """
        self.log("Starting code execution...")
        
        # Get plan from shared context if not provided
        if plan is None and self.shared:
            plan = self.shared.get_plan()
        
        if not plan:
            return EngineerResult(
                plan_summary="No plan available",
                changes=[],
                success=False,
                files_modified=[],
                files_created=[],
                errors=["No plan provided"]
            )
        
        # Get context
        nav_context = ""
        if self.shared and self.shared.has_navigation_result():
            nav_result = self.shared.get_navigation_result()
            nav_context = nav_result.to_context()
        
        # Generate code changes from plan
        changes = self._generate_changes(plan, nav_context)
        
        # Apply changes if requested
        if apply_changes and not self.dry_run:
            self._apply_changes(changes)
        
        # Build result
        result = EngineerResult(
            plan_summary=plan.summary,
            changes=changes,
            success=all(c.applied or not apply_changes for c in changes),
            files_modified=[c.file_path for c in changes if c.change_type == ChangeType.MODIFY and c.applied],
            files_created=[c.file_path for c in changes if c.change_type == ChangeType.CREATE and c.applied],
            errors=[c.error for c in changes if c.error]
        )
        
        # Store in shared context
        if self.shared:
            self.shared.add_code_changes(changes)
        
        self.log(f"Execution complete: {len(result.files_modified)} modified, {len(result.files_created)} created")
        
        return result
    
    def _generate_changes(
        self,
        plan: Any,
        nav_context: str
    ) -> List[CodeChange]:
        """Generate code changes from plan."""
        # Build prompt
        steps_text = "\n".join(str(s) for s in plan.steps)
        affected_text = "\n".join(f"- {f}" for f in plan.affected_files)
        
        # Get existing code for affected files
        existing_code = self._get_existing_code(plan.affected_files)
        
        prompt = f"""{ENGINEER_SYSTEM_PROMPT}

## Plan Summary
{plan.summary}

## Steps to Execute
{steps_text}

## Affected Files
{affected_text}

{nav_context}

## Existing Code
{existing_code}

Generate the code changes needed to implement this plan.
For each file that needs modification, provide:
1. SEARCH block with exact code to find
2. REPLACE block with the new code

For new files, provide complete file content.
Use the exact output format specified.
"""
        
        response = self.generate(prompt, max_tokens=4000)
        
        return self._parse_changes(response)
    
    def _get_existing_code(self, file_paths: List[str]) -> str:
        """Get existing code for files using Context-OS."""
        if not self.facade:
            raise RuntimeError(
                "Engineer Agent requires ContextOSFacade.\n"
                "Run: python scripts/prepare_context.py <path_to_codebase>"
            )
        
        # Require compile_context
        if not hasattr(self.facade, 'compile_context'):
            raise RuntimeError(
                "Engineer Agent requires compile_context method.\n"
                "Ensure Context-OS is properly initialized."
            )
        
        parts = []
        
        # Get task summary for better context compilation
        task = ""
        if self.shared and self.shared.has("pm_result"):
            task = self.shared.get("pm_result").task_summary
        
        # Use compile_context for context
        compiled = self.facade.compile_context(
            query=task or "implementation",
            agent_type="engineer",
            budget=5000
        )
        if compiled.content:
            parts.append("### Compiled Context")
            parts.append(compiled.content[:3000])
        
        # Require find_imports
        if not hasattr(self.facade, 'find_imports'):
            raise RuntimeError(
                "Engineer Agent requires find_imports method.\n"
                "Ensure Context-OS graph is properly initialized."
            )
        
        # Get file contents with imports
        for path in file_paths[:5]:  # Limit
            content = self.facade.get_file_content(path)
            if content:
                parts.append(f"### {path}")
                parts.append(f"```python\n{content[:2000]}\n```")
                
                imports = self.facade.find_imports(path)
                if imports:
                    parts.append(f"Imports: {', '.join(imp.module for imp in imports[:10])}")
        
        return "\n\n".join(parts)
    
    def _parse_changes(self, response: str) -> List[CodeChange]:
        """Parse LLM response into CodeChanges."""
        changes = []
        
        # Split by change blocks
        blocks = re.split(r'(?=CHANGE:)', response)
        
        for block in blocks:
            if not block.strip() or not block.strip().startswith("CHANGE"):
                continue
            
            change = self._parse_change_block(block)
            if change:
                changes.append(change)
        
        return changes
    
    def _parse_change_block(self, block: str) -> Optional[CodeChange]:
        """Parse a single change block."""
        lines = block.split('\n')
        
        description = ""
        file_path = ""
        change_type = ChangeType.MODIFY
        search_content = ""
        replace_content = ""
        new_content = ""
        
        current_section = None
        in_code_block = False
        code_lines = []
        
        for line in lines:
            stripped = line.strip()
            
            # Check for section headers
            if stripped.upper().startswith("CHANGE:"):
                description = stripped[7:].strip()
                continue
            elif stripped.upper().startswith("FILE:"):
                file_path = stripped[5:].strip()
                continue
            elif stripped.upper().startswith("TYPE:"):
                type_str = stripped[5:].strip().upper()
                if "CREATE" in type_str:
                    change_type = ChangeType.CREATE
                elif "DELETE" in type_str:
                    change_type = ChangeType.DELETE
                continue
            elif stripped.upper().startswith("SEARCH:"):
                current_section = "search"
                continue
            elif stripped.upper().startswith("REPLACE:"):
                current_section = "replace"
                continue
            elif stripped.upper().startswith("CONTENT:"):
                current_section = "content"
                continue
            
            # Handle code blocks
            if stripped.startswith("```"):
                if in_code_block:
                    # End of code block
                    content = "\n".join(code_lines)
                    if current_section == "search":
                        search_content = content
                    elif current_section == "replace":
                        replace_content = content
                    elif current_section == "content":
                        new_content = content
                    code_lines = []
                in_code_block = not in_code_block
                continue
            
            if in_code_block:
                code_lines.append(line)
        
        if not file_path:
            return None
        
        return CodeChange(
            file_path=file_path,
            change_type=change_type,
            description=description,
            search=search_content if search_content else None,
            replace=replace_content if replace_content else None,
            new_content=new_content if new_content else None
        )
    
    def _apply_changes(self, changes: List[CodeChange]):
        """Apply code changes to files."""
        for change in changes:
            try:
                if change.change_type == ChangeType.CREATE:
                    self._apply_create(change)
                elif change.change_type == ChangeType.MODIFY:
                    self._apply_modify(change)
                elif change.change_type == ChangeType.DELETE:
                    self._apply_delete(change)
            except Exception as e:
                change.error = str(e)
                self.log(f"Error applying {change}: {e}")
    
    def _apply_create(self, change: CodeChange):
        """Create a new file."""
        if not change.new_content:
            change.error = "No content provided for new file"
            return
        
        path = Path(change.file_path)
        
        # Create parent directories
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Write file
        path.write_text(change.new_content, encoding='utf-8')
        
        change.applied = True
        self._applied_changes.append(change)
        self.log(f"Created: {change.file_path}")
    
    def _apply_modify(self, change: CodeChange):
        """Modify an existing file."""
        path = Path(change.file_path)
        
        if not path.exists():
            # Try relative to facade codebase
            if self.facade:
                path = Path(self.facade.codebase_path) / change.file_path
        
        if not path.exists():
            change.error = f"File not found: {change.file_path}"
            return
        
        # Read current content
        original = path.read_text(encoding='utf-8')
        change.original_content = original
        
        if change.search and change.replace is not None:
            # Search and replace
            if change.search in original:
                new_content = original.replace(change.search, change.replace, 1)
                path.write_text(new_content, encoding='utf-8')
                change.applied = True
                self._applied_changes.append(change)
                self.log(f"Modified: {change.file_path}")
            else:
                change.error = "Search pattern not found in file"
        else:
            change.error = "No search/replace content provided"
    
    def _apply_delete(self, change: CodeChange):
        """Delete a file."""
        path = Path(change.file_path)
        
        if path.exists():
            change.original_content = path.read_text(encoding='utf-8')
            path.unlink()
            change.applied = True
            self._applied_changes.append(change)
            self.log(f"Deleted: {change.file_path}")
        else:
            change.error = f"File not found: {change.file_path}"
    
    def rollback(self) -> List[str]:
        """Rollback all applied changes."""
        self.log("Rolling back changes...")
        
        rolled_back = []
        
        for change in reversed(self._applied_changes):
            try:
                if change.change_type == ChangeType.CREATE:
                    # Delete created file
                    Path(change.file_path).unlink(missing_ok=True)
                    rolled_back.append(f"Deleted: {change.file_path}")
                    
                elif change.change_type == ChangeType.MODIFY:
                    # Restore original content
                    if change.original_content is not None:
                        Path(change.file_path).write_text(
                            change.original_content, encoding='utf-8'
                        )
                        rolled_back.append(f"Restored: {change.file_path}")
                        
                elif change.change_type == ChangeType.DELETE:
                    # Recreate deleted file
                    if change.original_content is not None:
                        Path(change.file_path).write_text(
                            change.original_content, encoding='utf-8'
                        )
                        rolled_back.append(f"Recreated: {change.file_path}")
                        
            except Exception as e:
                rolled_back.append(f"Failed to rollback {change.file_path}: {e}")
        
        self._applied_changes.clear()
        self.log(f"Rolled back {len(rolled_back)} changes")
        
        return rolled_back
    
    def execute_step(
        self,
        step: Any,
        context: str = ""
    ) -> CodeChange:
        """Execute a single plan step."""
        self.log(f"Executing step: {step.description}")
        
        # Generate code for this specific step
        prompt = f"""{ENGINEER_SYSTEM_PROMPT}

## Step to Execute
{step}

File: {step.file_path or "Determine from step"}
Details: {step.details or "N/A"}

{context}

Generate the code change for this step.
"""
        
        response = self.generate(prompt, max_tokens=2000)
        changes = self._parse_changes(response)
        
        if changes:
            change = changes[0]
            if not self.dry_run:
                self._apply_changes([change])
            return change
        
        return CodeChange(
            file_path=step.file_path or "unknown",
            change_type=ChangeType.MODIFY,
            description=step.description,
            error="Failed to generate code for step"
        )
