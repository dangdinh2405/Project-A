"""
Test script for Multi-Agent System.

Tests each agent individually and the full workflow.
"""

import sys
from pathlib import Path

# Add agent module to path
AGENT_PATH = Path(__file__).parent.parent
sys.path.insert(0, str(AGENT_PATH))

from facade import ContextOSFacade
from shared import SharedContext
from agents import (
    PMAgent, 
    NavigatorAgent, 
    ArchitectAgent, 
    EngineerAgent, 
    QAAgent,
    Orchestrator,
    WorkflowType
)


def test_pm_agent():
    """Test PM Agent."""
    print("\n" + "="*60)
    print("Testing PM Agent")
    print("="*60)
    
    shared = SharedContext()
    pm = PMAgent(shared=shared, verbose=True)
    
    # Test with a sample request
    result = pm.run("Add user authentication with JWT tokens")
    
    print("\n--- PMResult ---")
    print(f"Summary: {result.task_summary[:200]}...")
    print(f"Scope: {result.scope}")
    print(f"Requirements: {len(result.requirements)}")
    for i, req in enumerate(result.requirements[:3], 1):
        print(f"  {i}. {req}")
    print(f"Acceptance Criteria: {len(result.acceptance_criteria)}")
    print(f"Clarifications: {len(result.clarifications)}")
    
    print("\n--- PRD Context ---")
    print(result.to_context()[:500])
    
    return result


def test_navigator_agent():
    """Test Navigator Agent."""
    print("\n" + "="*60)
    print("Testing Navigator Agent")
    print("="*60)
    
    shared = SharedContext()
    
    # Try to use Context OS if available
    try:
        facade = ContextOSFacade(
            codebase_path=str(Path(__file__).parent.parent.parent / "context-os"),
            auto_init=True
        )
        print("✅ Using ContextOSFacade")
    except Exception as e:
        print(f"⚠️ ContextOSFacade not available: {e}")
        facade = None
    
    navigator = NavigatorAgent(facade=facade, shared=shared, verbose=True)
    
    # Test navigation
    result = navigator.run("find user authentication")
    
    print("\n--- NavigationResult ---")
    print(f"Query: {result.query}")
    print(f"Found Items: {len(result.found_items)}")
    for item in result.found_items[:3]:
        name = item.name if hasattr(item, 'name') else str(item)
        print(f"  - {name}")
    
    print(f"Relationships:")
    for rel_type, items in result.relationships.items():
        if items:
            print(f"  {rel_type}: {len(items)}")
    
    print(f"Suggested Files: {len(result.suggested_files)}")
    print(f"Analysis: {result.analysis[:200]}...")
    
    return result


def test_architect_agent():
    """Test Architect Agent."""
    print("\n" + "="*60)
    print("Testing Architect Agent")
    print("="*60)
    
    shared = SharedContext()
    architect = ArchitectAgent(shared=shared, verbose=True)
    
    # Test with requirements
    result = architect.run(
        requirements=[
            "Add JWT authentication",
            "Create login endpoint",
            "Create register endpoint",
            "Add middleware for protected routes"
        ],
        task_description="Implement user authentication system"
    )
    
    print("\n--- RefactoringPlan ---")
    print(f"Summary: {result.summary[:200]}...")
    print(f"Complexity: {result.complexity}")
    print(f"Steps: {len(result.steps)}")
    for step in result.steps[:5]:
        print(f"  {step}")
    print(f"Affected Files: {len(result.affected_files)}")
    print(f"New Files: {len(result.new_files)}")
    print(f"Risks: {len(result.risks)}")
    
    return result


def test_engineer_agent():
    """Test Engineer Agent (dry run)."""
    print("\n" + "="*60)
    print("Testing Engineer Agent (DRY RUN)")
    print("="*60)
    
    shared = SharedContext()
    
    # First create a plan
    architect = ArchitectAgent(shared=shared, verbose=False)
    plan = architect.run(
        requirements=["Create hello world function"],
        task_description="Create a simple hello world module"
    )
    
    # Test engineer with dry_run
    engineer = EngineerAgent(shared=shared, verbose=True, dry_run=True)
    result = engineer.run(plan=plan, apply_changes=False)
    
    print("\n--- EngineerResult ---")
    print(f"Success: {result.success}")
    print(f"Changes: {len(result.changes)}")
    for change in result.changes[:5]:
        print(f"  {change}")
    print(f"Files Modified: {len(result.files_modified)}")
    print(f"Files Created: {len(result.files_created)}")
    print(f"Errors: {len(result.errors)}")
    
    return result


def test_qa_agent():
    """Test QA Agent."""
    print("\n" + "="*60)
    print("Testing QA Agent")
    print("="*60)
    
    shared = SharedContext()
    
    # Get working directory
    working_dir = str(Path(__file__).parent.parent.parent / "context-os")
    
    qa = QAAgent(
        shared=shared, 
        verbose=True,
        working_dir=working_dir,
        test_command="pytest",
        lint_command="ruff check"
    )
    
    # Run QA (will fail if pytest/ruff not installed)
    try:
        result = qa.run(run_tests=False, run_lint=True)
        
        print("\n--- QAResult ---")
        print(f"Passed: {result.passed}")
        print(f"Test Results: {len(result.test_results)}")
        print(f"Lint Errors: {len(result.lint_errors)}")
        for err in result.lint_errors[:5]:
            print(f"  {err.file_path}:{err.line} [{err.rule}] {err.message[:50]}")
        print(f"Suggestions: {len(result.suggestions)}")
        print(f"Summary: {result.summary}")
        
    except Exception as e:
        print(f"⚠️ QA test skipped: {e}")
        result = None
    
    return result


def test_orchestrator():
    """Test Orchestrator."""
    print("\n" + "="*60)
    print("Testing Orchestrator")
    print("="*60)
    
    shared = SharedContext()
    
    orchestrator = Orchestrator(
        shared=shared,
        verbose=True,
        max_retries=1
    )
    
    print(f"Agents: {list(orchestrator.agents.keys())}")
    print(f"Status: {orchestrator.get_status()}")
    
    # Test a simple workflow (just PM for quick test)
    print("\n--- Testing PM-only (quick test) ---")
    
    pm_result = orchestrator.agents["pm"].run("Add logging to all API endpoints")
    print(f"PM completed: scope={pm_result.scope}")
    
    return orchestrator


def test_full_workflow():
    """Test full workflow (PM → Navigator → Architect)."""
    print("\n" + "="*60)
    print("Testing Full Workflow (PM → Navigator → Architect)")
    print("="*60)
    
    shared = SharedContext()
    
    # Initialize agents
    pm = PMAgent(shared=shared, verbose=True)
    navigator = NavigatorAgent(shared=shared, verbose=True)
    architect = ArchitectAgent(shared=shared, verbose=True)
    
    # Step 1: PM
    print("\n[1/3] Running PM Agent...")
    pm_result = pm.run("Add rate limiting to API endpoints")
    print(f"✅ PM complete: {pm_result.scope} scope")
    
    # Step 2: Navigator  
    print("\n[2/3] Running Navigator Agent...")
    nav_result = navigator.run(pm_result.task_summary)
    print(f"✅ Navigator complete: {len(nav_result.found_items)} items found")
    
    # Step 3: Architect
    print("\n[3/3] Running Architect Agent...")
    plan = architect.run()
    print(f"✅ Architect complete: {len(plan.steps)} steps planned")
    
    print("\n" + "="*60)
    print("WORKFLOW COMPLETE")
    print("="*60)
    print(plan.to_context()[:800])
    
    return plan


def main():
    """Run all tests."""
    print("="*60)
    print("Multi-Agent System Test Suite")
    print("="*60)
    
    tests = [
        ("PM Agent", test_pm_agent),
        ("Navigator Agent", test_navigator_agent),
        ("Architect Agent", test_architect_agent),
        ("Engineer Agent", test_engineer_agent),
        ("QA Agent", test_qa_agent),
        ("Orchestrator", test_orchestrator),
    ]
    
    results = {}
    
    for name, test_func in tests:
        try:
            result = test_func()
            results[name] = "✅ PASSED"
        except Exception as e:
            results[name] = f"❌ FAILED: {e}"
            print(f"\n❌ {name} failed: {e}")
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    for name, status in results.items():
        print(f"  {name}: {status}")
    
    # Optional: Run full workflow
    print("\n" + "="*60)
    run_full = input("Run full workflow test? (y/n): ").strip().lower()
    if run_full == 'y':
        try:
            test_full_workflow()
        except Exception as e:
            print(f"❌ Full workflow failed: {e}")


if __name__ == "__main__":
    main()
