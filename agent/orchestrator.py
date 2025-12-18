"""
SDLC Orchestrator.

Manages the full pipeline of agents with dependency resolution.
Supports both full pipeline and individual agent testing.

Usage:
    # Full pipeline
    orchestrator = Orchestrator(codebase_path, db_path)
    result = orchestrator.run("Add JWT authentication")
    
    # Individual agents with auto-dependencies
    result = orchestrator.run_agent("navigator", "find auth code")  # auto-runs PM first
    result = orchestrator.run_agent("architect")  # auto-runs PM + Navigator first
"""

from dataclasses import dataclass, field
from typing import Optional, Any, Dict, List
from pathlib import Path
import sys

# Add paths
AGENT_PATH = Path(__file__).parent
CONTEXT_OS_PATH = AGENT_PATH.parent / "context-os" / "src"
sys.path.insert(0, str(AGENT_PATH))
sys.path.insert(0, str(CONTEXT_OS_PATH))

from shared import SharedContext
from facade import ContextOSFacade
from agents import PMAgent, NavigatorAgent, ArchitectAgent, EngineerAgent, QAAgent


@dataclass
class PipelineResult:
    """Result from Orchestrator pipeline."""
    success: bool
    stages_completed: List[str]
    pm_result: Optional[Any] = None
    navigation_result: Optional[Any] = None
    plan: Optional[Any] = None
    changes: Optional[Any] = None
    qa_result: Optional[Any] = None
    error: Optional[str] = None
    
    def summary(self) -> str:
        """Get pipeline summary."""
        parts = [
            f"Pipeline: {'✅ SUCCESS' if self.success else '❌ FAILED'}",
            f"Stages: {' → '.join(self.stages_completed)}"
        ]
        if self.error:
            parts.append(f"Error: {self.error}")
        return "\n".join(parts)


# Agent dependency chain
AGENT_DEPENDENCIES = {
    "pm": [],  # PM has no dependencies
    "navigator": ["pm"],  # Navigator needs PM first
    "architect": ["pm", "navigator"],  # Architect needs PM + Navigator
    "engineer": ["pm", "navigator", "architect"],  # Engineer needs plan
    "qa": ["pm", "navigator", "architect", "engineer"],  # QA needs code changes
}


class Orchestrator:
    """
    SDLC Pipeline Orchestrator.
    
    Manages agent execution with:
    - Full pipeline support
    - Individual agent testing with auto-dependencies
    - Shared context management
    - Error handling and recovery
    
    Example:
        orch = Orchestrator("e:/my-project", "e:/my-project/.context-os")
        
        # Full pipeline
        result = orch.run("Add user authentication")
        
        # Just PM
        result = orch.run_agent("pm", "Add auth")
        
        # Navigator (auto-runs PM first)
        result = orch.run_agent("navigator", "find auth")
        
        # Architect (auto-runs PM + Navigator first)
        result = orch.run_agent("architect")
    """
    
    def __init__(
        self,
        codebase_path: str,
        db_path: Optional[str] = None,
        verbose: bool = True
    ):
        """
        Initialize Orchestrator.
        
        Args:
            codebase_path: Path to codebase
            db_path: Path to .context-os directory (auto-detected if None)
            verbose: Print progress
        """
        self.codebase_path = Path(codebase_path)
        self.db_path = Path(db_path) if db_path else self.codebase_path / ".context-os"
        self.verbose = verbose
        
        # Initialize facade
        if self.db_path.exists():
            self.facade = ContextOSFacade(str(self.codebase_path), str(self.db_path))
            self.log("✅ Loaded indexed codebase")
        else:
            self.facade = None
            self.log("⚠️ No indexed codebase. Run prepare_context.py first!")
        
        # Shared context - persists across agents
        self.shared = SharedContext()
        
        # Track completed stages
        self._completed_stages: List[str] = []
        
        # User request
        self._user_request: str = ""
    
    def log(self, msg: str):
        """Print if verbose."""
        if self.verbose:
            print(f"[orchestrator] {msg}")
    
    def run(self, user_request: str, stop_after: Optional[str] = None) -> PipelineResult:
        """
        Run full pipeline.
        
        Args:
            user_request: User's task/feature request
            stop_after: Optional - stop after this stage (pm, navigator, architect, engineer, qa)
            
        Returns:
            PipelineResult with all stage results
        """
        self._user_request = user_request
        self._completed_stages = []
        
        self.log(f"🚀 Starting pipeline: {user_request[:50]}...")
        
        result = PipelineResult(success=False, stages_completed=[])
        
        try:
            # 1. PM Agent
            self.log("\n📋 Stage 1: PM Agent")
            result.pm_result = self._run_pm(user_request)
            self._completed_stages.append("pm")
            if stop_after == "pm":
                result.success = True
                result.stages_completed = self._completed_stages.copy()
                return result
            
            # 2. Navigator Agent
            self.log("\n🔍 Stage 2: Navigator Agent")
            result.navigation_result = self._run_navigator()
            self._completed_stages.append("navigator")
            if stop_after == "navigator":
                result.success = True
                result.stages_completed = self._completed_stages.copy()
                return result
            
            # 3. Architect Agent
            self.log("\n🏗️ Stage 3: Architect Agent")
            result.plan = self._run_architect()
            self._completed_stages.append("architect")
            if stop_after == "architect":
                result.success = True
                result.stages_completed = self._completed_stages.copy()
                return result
            
            # 4. Engineer Agent
            self.log("\n⚙️ Stage 4: Engineer Agent")
            result.changes = self._run_engineer()
            self._completed_stages.append("engineer")
            if stop_after == "engineer":
                result.success = True
                result.stages_completed = self._completed_stages.copy()
                return result
            
            # 5. QA Agent
            self.log("\n🧪 Stage 5: QA Agent")
            result.qa_result = self._run_qa()
            self._completed_stages.append("qa")
            
            result.success = True
            result.stages_completed = self._completed_stages.copy()
            
            self.log("\n✅ Pipeline complete!")
            
        except Exception as e:
            result.error = str(e)
            result.stages_completed = self._completed_stages.copy()
            self.log(f"\n❌ Pipeline failed at stage {self._completed_stages[-1] if self._completed_stages else 'start'}: {e}")
        
        return result
    
    def run_agent(
        self, 
        agent_name: str, 
        query: Optional[str] = None
    ) -> Any:
        """
        Run a specific agent with auto-dependency resolution.
        
        Args:
            agent_name: pm, navigator, architect, engineer, qa
            query: Query/request (required for pm, optional for others)
            
        Returns:
            Agent result
        """
        agent_name = agent_name.lower()
        
        if agent_name not in AGENT_DEPENDENCIES:
            raise ValueError(f"Unknown agent: {agent_name}. Valid: {list(AGENT_DEPENDENCIES.keys())}")
        
        # Run dependencies first
        deps = AGENT_DEPENDENCIES[agent_name]
        for dep in deps:
            if dep not in self._completed_stages:
                self.log(f"📌 Running dependency: {dep}")
                self.run_agent(dep, query if dep == "pm" else None)
        
        # Run target agent
        self.log(f"\n▶️ Running: {agent_name}")
        
        if agent_name == "pm":
            if not query:
                raise ValueError("PM agent requires a query/request")
            self._user_request = query
            return self._run_pm(query)
        elif agent_name == "navigator":
            return self._run_navigator(query)
        elif agent_name == "architect":
            return self._run_architect()
        elif agent_name == "engineer":
            return self._run_engineer()
        elif agent_name == "qa":
            return self._run_qa()
    
    def _run_pm(self, request: str) -> Any:
        """Run PM Agent."""
        pm = PMAgent(facade=self.facade, shared=self.shared, verbose=self.verbose)
        result = pm.run(request)
        self._completed_stages.append("pm")
        return result
    
    def _run_navigator(self, query: Optional[str] = None) -> Any:
        """Run Navigator Agent."""
        navigator = NavigatorAgent(facade=self.facade, shared=self.shared, verbose=self.verbose)
        
        # Use PM task summary if no query provided
        search_query = query
        if not search_query and self.shared.has("pm_result"):
            pm_result = self.shared.get("pm_result")
            search_query = pm_result.task_summary
        
        result = navigator.run(search_query or self._user_request)
        self._completed_stages.append("navigator")
        return result
    
    def _run_architect(self) -> Any:
        """Run Architect Agent."""
        architect = ArchitectAgent(facade=self.facade, shared=self.shared, verbose=self.verbose)
        result = architect.run()
        self._completed_stages.append("architect")
        return result
    
    def _run_engineer(self, dry_run: bool = True) -> Any:
        """Run Engineer Agent."""
        engineer = EngineerAgent(
            facade=self.facade, 
            shared=self.shared, 
            verbose=self.verbose,
            dry_run=dry_run  # Safe by default
        )
        result = engineer.run()
        self._completed_stages.append("engineer")
        return result
    
    def _run_qa(self) -> Any:
        """Run QA Agent."""
        qa = QAAgent(
            shared=self.shared,
            verbose=self.verbose,
            working_dir=str(self.codebase_path)
        )
        result = qa.run(run_tests=False, run_lint=True)  # Lint only by default
        self._completed_stages.append("qa")
        return result
    
    def reset(self):
        """Reset pipeline state for new run."""
        self.shared = SharedContext()
        self._completed_stages = []
        self._user_request = ""
        self.log("🔄 Pipeline reset")


# CLI entry point
if __name__ == "__main__":
    import argparse
    
    def print_pm_result(result):
        """Pretty print PM result."""
        print("\n" + "="*60)
        print("📋 PM AGENT RESULT")
        print("="*60)
        
        # Check if needs clarification
        if result.needs_clarification:
            print("\n⚠️ NEEDS CLARIFICATION ⚠️")
            print("PM Agent needs more information before proceeding.")
        
        print(f"\n📝 Summary:\n{result.task_summary}\n")
        print(f"📏 Scope: {result.scope} ({result.estimated_effort})")
        
        if result.requirements:
            print(f"\n📋 Requirements ({len(result.requirements)}):")
            for i, req in enumerate(result.requirements, 1):
                print(f"   {i}. {req}")
        
        if result.acceptance_criteria:
            print(f"\n✅ Acceptance Criteria ({len(result.acceptance_criteria)}):")
            for i, ac in enumerate(result.acceptance_criteria, 1):
                print(f"   {i}. {ac}")
        
        if result.related_features:
            print(f"\n🔗 Related Features:")
            for f in result.related_features:
                print(f"   {f}")
        
        if result.clarifications:
            print(f"\n❓ Clarifications Needed:")
            for q in result.clarifications:
                print(f"   • {q}")
    
    def print_nav_result(result):
        """Pretty print Navigator result."""
        print("\n" + "="*60)
        print("🔍 NAVIGATOR RESULT")
        print("="*60)
        print(f"\n🔎 Query: {result.query}")
        print(f"\n📦 Found Items ({len(result.found_items)}):")
        for item in result.found_items[:10]:
            name = item.name if hasattr(item, 'name') else str(item)
            node_type = item.node_type if hasattr(item, 'node_type') else ''
            file_path = item.file_path if hasattr(item, 'file_path') else ''
            print(f"   • {name} ({node_type}) - {Path(file_path).name if file_path else ''}")
        if result.relationships:
            print(f"\n🔗 Relationships:")
            for key, items in result.relationships.items():
                if items:
                    print(f"   {key}: {', '.join(items[:5])}")
        if result.suggested_files:
            print(f"\n📁 Suggested Files:")
            for f in result.suggested_files[:5]:
                print(f"   • {f}")
        if result.analysis:
            print(f"\n📊 Analysis:\n{result.analysis}")
    
    def print_plan_result(result):
        """Pretty print Architect result."""
        print("\n" + "="*60)
        print("🏗️ ARCHITECT PLAN")
        print("="*60)
        print(f"\n📝 Summary: {result.summary}")
        print(f"⚡ Complexity: {result.complexity.upper()}")
        print(f"\n📋 Steps ({len(result.steps)}):")
        for step in result.steps:
            print(f"   {step}")
            if step.file_path:
                print(f"      File: {step.file_path}")
        if result.affected_files:
            print(f"\n📁 Affected Files:")
            for f in result.affected_files:
                print(f"   • {f}")
        if result.new_files:
            print(f"\n📄 New Files:")
            for f in result.new_files:
                print(f"   • {f}")
        if result.risks:
            print(f"\n⚠️ Risks:")
            for r in result.risks:
                print(f"   • {r}")
    
    def print_result(agent_name, result):
        """Print result based on agent type."""
        if agent_name == "pm":
            print_pm_result(result)
        elif agent_name == "navigator":
            print_nav_result(result)
        elif agent_name == "architect":
            print_plan_result(result)
        else:
            print(f"\n{'='*60}")
            print(f"Result: {result}")
    
    parser = argparse.ArgumentParser(description="SDLC Orchestrator")
    parser.add_argument("request", nargs="?", help="User request")
    parser.add_argument("--codebase", "-c", required=True, help="Path to codebase")
    parser.add_argument("--agent", "-a", help="Run specific agent (pm, navigator, architect)")
    parser.add_argument("--stop-after", "-s", help="Stop after stage")
    
    args = parser.parse_args()
    
    orch = Orchestrator(args.codebase)
    
    if args.agent:
        result = orch.run_agent(args.agent, args.request)
        print_result(args.agent, result)
    else:
        if not args.request:
            parser.error("Request required for full pipeline")
        result = orch.run(args.request, stop_after=args.stop_after)
        print(f"\n{'='*60}")
        print(result.summary())
        if result.pm_result:
            print_pm_result(result.pm_result)

