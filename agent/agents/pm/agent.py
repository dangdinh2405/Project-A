"""
PM Agent - Product Manager Agent.

Handles requirements analysis, PRD generation, and scope definition.
First agent in the workflow that clarifies user requests.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Any
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from agents.base import BaseAgent


@dataclass
class PMResult:
    """Result from PM Agent analysis."""
    task_summary: str
    requirements: List[str]
    acceptance_criteria: List[str]
    scope: str  # small/medium/large/info
    estimated_effort: str
    clarifications: List[str] = field(default_factory=list)
    related_features: List[str] = field(default_factory=list)
    needs_clarification: bool = False  # True if ambiguous request
    answer: str = ""  # Direct answer for informational questions
    
    @property
    def is_info_response(self) -> bool:
        """Check if this is an informational response (not a PRD)."""
        return self.scope == "info" or bool(self.answer)
    
    @property
    def is_complete(self) -> bool:
        """Check if PRD is complete enough to proceed."""
        # Info responses are always "complete" (they answered the question)
        if self.is_info_response:
            return True
        
        return (
            len(self.requirements) >= 1 and 
            not self.needs_clarification and
            not any('cannot' in r.lower() or 'clarification' in r.lower() for r in self.requirements)
        )
    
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
        
        if self.related_features:
            parts.append("")
            parts.append("### Related Features")
            for f in self.related_features:
                parts.append(f"- {f}")
        
        return "\n".join(parts)


PM_SYSTEM_PROMPT = """You are a Product Manager (PM) Agent specialized in analyzing software development requests.

Your responsibilities:
1. Understand what the user wants to build or modify
2. Break down requirements into clear, actionable items
3. Define acceptance criteria for success
4. Estimate scope and complexity
5. Answer informational questions about the codebase and database
6. **ASK CLARIFYING QUESTIONS** if the request is ambiguous

IMPORTANT RULES:
- If the user is asking a QUESTION about the codebase/database → Use ANSWER section to provide info
- If the request is UNCLEAR or AMBIGUOUS → Set NEEDS_CLARIFICATION: yes and list your questions
- If the user partialy answered previous clarifications → CHECK if you still need more info. If yes, ask the REMAINING questions.
- If the feature ALREADY EXISTS in the codebase → Explain this and ask what specifically to add/modify
- Focus on the WHAT, not the HOW (that's for Architect/Engineer)
- Be specific about expected behaviors
- Consider edge cases

Output format:
You must respond in a structured format with these sections:
- SUMMARY: One paragraph describing the task OR answer
- SCOPE: small/medium/large (use "info" for informational questions)
- NEEDS_CLARIFICATION: yes/no
- ANSWER: Direct answer if user asked an informational question (OMIT if not applicable)
- REQUIREMENTS: Numbered list of specific requirements (OMIT for info questions or if strictly clarifying)
- ACCEPTANCE_CRITERIA: List of testable criteria (OMIT depending on context)
- RELATED_FEATURES: Existing features that might be affected
- CLARIFICATIONS: Questions if anything is unclear
"""


class PMAgent(BaseAgent):
    """
    Product Manager Agent.
    
    First agent in the workflow that:
    - Analyzes user requests
    - Generates PRD (Product Requirements Document)
    - Defines scope and acceptance criteria
    - Identifies clarifications needed
    
    Example:
        pm = PMAgent(facade=facade, shared=shared)
        result = pm.run("Add user authentication with JWT")
        
        # Result contains:
        # - task_summary
        # - requirements list
        # - acceptance_criteria
        # - scope estimate
    """
    
    def __init__(
        self,
        facade: Any = None,
        shared: Any = None,
        llm: Any = None,
        verbose: bool = True
    ):
        super().__init__(
            name="pm",
            facade=facade,
            shared=shared,
            llm=llm,
            verbose=verbose
        )
    
    def run(self, user_request: str) -> PMResult:
        """
        Analyze user request and generate PRD.
        
        Uses smart context compilation to get:
        - Project summary
        - Directory structure
        - Module summaries
        - Semantic search for related code
        
        Args:
            user_request: The user's task/feature request
            
        Returns:
            PMResult with requirements and scope
            
        Raises:
            ValueError: If facade not provided (codebase context required)
        """
        self.log(f"Analyzing request: {user_request[:100]}...")
        
        # REQUIRE codebase context
        if not self.facade:
            raise ValueError(
                "PM Agent requires ContextOSFacade with indexed codebase.\n"
                "Run: python scripts/prepare_context.py <path_to_codebase>\n"
                "Then: facade = ContextOSFacade(codebase_path, db_path)"
            )
        
        # Use smart context compilation for PM agent
        try:
            # compile_context with agent_type="pm" provides:
            # - project_summary (35% budget)
            # - directory_tree (25% budget)
            # - module_summaries (25% budget)
            # - semantic search results (15% budget)
            compiled = self.facade.compile_context(
                query=user_request,
                agent_type="pm",
                budget=6000  # ~6k tokens for context
            )
            
            codebase_context = compiled.content
            self.log(f"Compiled context: {compiled.token_count} tokens, {len(compiled.files_included)} files")
            
        except Exception as e:
            self.log(f"Warning: compile_context failed: {e}, using basic context")
            # Fallback to basic context
            try:
                project_summary = self.facade.get_project_summary()
                codebase_tree = self.facade.get_codebase_tree(depth=2)
                
                codebase_context = f"""
## Existing Codebase

### Project Overview
{project_summary.content if project_summary else 'No summary available'}

### Structure
```
{codebase_tree or 'No tree available'}
```
"""
            except Exception as e2:
                raise ValueError(f"Failed to get codebase context: {e2}")
        
        # Get database context if available
        db_context_str = ""
        if self.shared and self.shared.has("db_context"):
            db_context = self.shared.get("db_context")
            if db_context:
                db_context_str = f"""
## Database Context
{db_context.to_context_string(max_tables=15) if hasattr(db_context, 'to_context_string') else str(db_context)}
"""
                self.log(f"DB context: {len(db_context.tables) if hasattr(db_context, 'tables') else 'N/A'} tables")
        
        # Build prompt
        prompt = f"""{PM_SYSTEM_PROMPT}

## Codebase Context
{codebase_context}
{db_context_str}
## User Request
{user_request}

Analyze this request considering the existing codebase and database schema. Provide:
1. SUMMARY: Clear description of what needs to be done
2. SCOPE: small (few hours) / medium (1-2 days) / large (3+ days)
3. REQUIREMENTS: Specific, numbered requirements
4. ACCEPTANCE_CRITERIA: Testable success criteria
5. RELATED_FEATURES: Existing code that might be affected or reused
6. CLARIFICATIONS: Questions if anything is unclear

If the user is asking about the DATABASE:
- Describe what tables/data exist
- Explain relationships between tables
- Answer their specific question about the DB

Be thorough but concise. Focus on WHAT, not HOW. Recall: Omit ANSWER if not asked a question.
"""
        
        # Generate analysis
        llm_error = None
        try:
            response = self.generate(prompt, max_tokens=2000)
            self.log(f"LLM Response length: {len(response)} chars")
            if len(response) < 50:
                self.log(f"⚠️ Short response: {response}")
            # Debug: show first 500 chars of response
            if self.verbose:
                print(f"[pm] Response preview: {response[:500]}...")
            
            # Check if response is actually an error
            if response.startswith("Error:"):
                llm_error = response
                response = ""
        except Exception as e:
            self.log(f"❌ LLM Error: {e}")
            llm_error = str(e)
            response = ""
        
        # If LLM failed, raise immediately with the error
        if not response and llm_error:
            raise RuntimeError(f"LLM failed: {llm_error}")
        
        # Parse response
        result = self._parse_response(response, user_request)
        
        # Debug: show parsed values
        if self.verbose:
            print(f"[pm] Parsed - Summary: {len(result.task_summary)} chars, Requirements: {len(result.requirements)}, Acceptance: {len(result.acceptance_criteria)}")
        
        # Store in shared context
        if self.shared:
            self.shared.set("pm_result", result)
            self.shared.set("user_request", user_request)
        
        self.log(f"Analysis complete. Scope: {result.scope}")
        
        return result
    
    def _parse_response(self, response: str, original_request: str) -> PMResult:
        """Parse LLM response into PMResult."""
        lines = response.split('\n')
        
        summary = ""
        scope = "medium"
        requirements = []
        acceptance_criteria = []
        related_features = []
        clarifications = []
        answer = ""  # For informational responses
        
        current_section = None
        needs_clarification = False
        
        for line in lines:
            line = line.strip()
            # Remove markdown formatting: #, -, *, •
            line_upper = line.upper().lstrip('#-*• ').strip()
            if line_upper.startswith("SUMMARY"):
                current_section = "summary"
                # Check for inline content after colon
                if ":" in line:
                    inline_content = line.split(":", 1)[1].strip()
                    if inline_content:
                        summary = inline_content + " "
                continue
            elif line_upper.startswith("NEEDS_CLARIFICATION") or line_upper.startswith("NEEDS CLARIFICATION"):
                # Check for yes/no
                if "yes" in line.lower():
                    needs_clarification = True
                continue
            elif line_upper.startswith("SCOPE"):
                current_section = "scope"
                # Try to extract scope from same line
                if "small" in line.lower():
                    scope = "small"
                elif "large" in line.lower():
                    scope = "large"
                elif "info" in line.lower():
                    scope = "info"
                continue
            elif line_upper.startswith("ANSWER"):
                current_section = "answer"
                continue
            elif line_upper.startswith("REQUIREMENT"):
                current_section = "requirements"
                continue
            elif line_upper.startswith("ACCEPTANCE"):
                current_section = "acceptance"
                continue
            elif line_upper.startswith("RELATED"):
                current_section = "related"
                continue
            elif line_upper.startswith("CLARIFICATION"):
                current_section = "clarifications"
                continue
            
            if not line:
                continue
            
            # Add to current section
            if current_section == "summary":
                summary += line + " "
            elif current_section == "scope":
                if "small" in line.lower():
                    scope = "small"
                elif "large" in line.lower():
                    scope = "large"
            elif current_section == "answer":
                answer += line + "\n"
            elif current_section == "requirements":
                # Remove numbering
                clean = line.lstrip('0123456789.-) ')
                if clean:
                    requirements.append(clean)
            elif current_section == "acceptance":
                clean = line.lstrip('0123456789.-) []')
                if clean:
                    acceptance_criteria.append(clean)
            elif current_section == "related":
                clean = line.lstrip('0123456789.-) ')
                if clean and clean.lower() != "none":
                    related_features.append(clean)
            elif current_section == "clarifications":
                clean = line.lstrip('0123456789.-) ')
                if clean and clean.lower() != "none":
                    clarifications.append(clean)
        
        # FAIL if parsing failed - don't silently use fallback
        if not summary or summary.startswith("Error:"):
            raise RuntimeError(
                f"LLM response invalid or error. Cannot parse PRD.\n"
                f"Response: {response[:200]}..."
            )
        
        # Allow empty requirements if needs_clarification OR it's an info response
        is_info_response = scope == "info" or bool(answer.strip())
        if not requirements and not needs_clarification and not is_info_response:
            raise RuntimeError(
                f"LLM response missing requirements. Cannot generate PRD.\n"
                f"Parsed summary: {summary[:100]}"
            )
        
        # Normalize scope (default to medium if unclear, but allow "info")
        if scope not in ["small", "medium", "large", "info"]:
            scope = "medium"
        
        # Estimate effort based on scope
        effort_map = {
            "small": "Few hours",
            "medium": "1-2 days",
            "large": "3+ days",
            "info": "N/A (informational)"
        }
        
        # If needs clarification, set effort as "TBD"
        effort = effort_map.get(scope, "Unknown")
        if needs_clarification:
            effort = "TBD (pending clarification)"
        
        return PMResult(
            task_summary=summary.strip(),
            requirements=requirements,
            acceptance_criteria=acceptance_criteria,
            scope=scope,
            estimated_effort=effort,
            clarifications=clarifications,
            related_features=related_features,
            needs_clarification=needs_clarification,
            answer=answer.strip()
        )
    
    def clarify(self, questions: List[str]) -> str:
        """
        Generate clarifying questions prompt.
        
        Args:
            questions: List of questions to ask user
            
        Returns:
            Formatted questions string
        """
        if not questions:
            return "No clarifications needed."
        
        parts = ["Before proceeding, please clarify:", ""]
        for i, q in enumerate(questions, 1):
            parts.append(f"{i}. {q}")
        
        return "\n".join(parts)
