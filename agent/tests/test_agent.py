"""
Test Individual Agents.

Quick test for each agent in isolation.
Usage: python test_agent.py [agent_name] [--codebase PATH]

Examples:
    python test_agent.py pm
    python test_agent.py navigator
    python test_agent.py navigator --codebase "e:/Project A/context-os"
    python test_agent.py all --codebase "e:/MyProject"
"""

import sys
import argparse
from pathlib import Path

# Add paths
AGENT_PATH = Path(__file__).parent.parent
CONTEXT_OS_PATH = AGENT_PATH.parent / "context-os" / "src"
sys.path.insert(0, str(AGENT_PATH))
sys.path.insert(0, str(CONTEXT_OS_PATH))

# Global codebase path (set by argparse)
CODEBASE_PATH = None


def test_pm():
    """Test PM Agent."""
    print("\n" + "="*50)
    print("🎯 Testing PM Agent")
    print("="*50)
    
    from shared import SharedContext
    from agents import PMAgent
    from facade import ContextOSFacade
    
    shared = SharedContext()
    
    # Use global codebase or default
    codebase = Path(CODEBASE_PATH) if CODEBASE_PATH else AGENT_PATH.parent / "context-os"
    db_path = codebase / ".context-os"
    
    print(f"📂 Codebase: {codebase}")
    
    facade = None
    if db_path.exists():
        print(f"✅ Loading indexed codebase")
        facade = ContextOSFacade(str(codebase), str(db_path))
    else:
        print("⚠️ No indexed codebase found. Run prepare_context.py first!")
        print(f"   python scripts/prepare_context.py \"{codebase}\"")
    
    pm = PMAgent(facade=facade, shared=shared, verbose=True)
    
    result = pm.run("Thêm chức năng authentication sử dụng JWT tokens")
    
    print("\n--- KẾT QUẢ ---")
    print(f"📋 Summary:\n{result.task_summary}\n")
    print(f"📏 Scope: {result.scope}")
    print(f"📝 Requirements ({len(result.requirements)}):")
    for i, req in enumerate(result.requirements, 1):
        print(f"   {i}. {req}")
    print(f"\n✅ Acceptance Criteria ({len(result.acceptance_criteria)}):")
    for i, ac in enumerate(result.acceptance_criteria, 1):
        print(f"   {i}. {ac}")
    if result.related_features:
        print(f"\n🔗 Related Features:")
        for f in result.related_features:
            print(f"   - {f}")
    
    return result


def test_navigator():
    """Test Navigator Agent."""
    print("\n" + "="*50)
    print("🔍 Testing Navigator Agent")
    print("="*50)
    
    from shared import SharedContext
    from agents import NavigatorAgent
    from facade import ContextOSFacade
    
    shared = SharedContext()
    
    # Use global codebase or default
    codebase = Path(CODEBASE_PATH) if CODEBASE_PATH else AGENT_PATH.parent / "context-os"
    db_path = codebase / ".context-os"
    
    print(f"📂 Codebase: {codebase}")
    
    if db_path.exists():
        print(f"✅ Loading indexed codebase")
        facade = ContextOSFacade(str(codebase), str(db_path))
    else:
        print("⚠️ No indexed codebase found. Run index_codebase.py first!")
        facade = None
    
    navigator = NavigatorAgent(facade=facade, shared=shared, verbose=True)
    
    result = navigator.run("find vector store implementation")
    
    print("\n--- KẾT QUẢ ---")
    print(f"🔎 Query: {result.query}")
    print(f"📦 Found: {len(result.found_items)} items")
    for item in result.found_items[:3]:
        name = item.name if hasattr(item, 'name') else str(item)
        print(f"   - {name}")
    print(f"🔗 Relationships: {sum(len(v) for v in result.relationships.values())}")
    print(f"📁 Suggested files: {len(result.suggested_files)}")
    
    return result


def test_architect():
    """Test Architect Agent."""
    print("\n" + "="*50)
    print("🏗️ Testing Architect Agent")
    print("="*50)
    
    from shared import SharedContext
    from agents import ArchitectAgent
    
    shared = SharedContext()
    architect = ArchitectAgent(shared=shared, verbose=True)
    
    result = architect.run(
        requirements=[
            "Add JWT authentication",
            "Create login/register endpoints",
            "Add auth middleware"
        ],
        task_description="Implement user authentication system"
    )
    
    print("\n--- KẾT QUẢ ---")
    print(f"📋 Summary: {result.summary[:80]}...")
    print(f"⚡ Complexity: {result.complexity}")
    print(f"📝 Steps ({len(result.steps)}):")
    for step in result.steps[:3]:
        print(f"   {step}")
    print(f"📁 Affected files: {len(result.affected_files)}")
    print(f"⚠️ Risks: {len(result.risks)}")
    
    return result


def test_engineer():
    """Test Engineer Agent (dry run)."""
    print("\n" + "="*50)
    print("⚙️ Testing Engineer Agent (DRY RUN)")
    print("="*50)
    
    from shared import SharedContext
    from agents import ArchitectAgent, EngineerAgent
    
    shared = SharedContext()
    
    # First create a plan
    architect = ArchitectAgent(shared=shared, verbose=False)
    plan = architect.run(
        requirements=["Create hello.py with greet function"],
        task_description="Create simple hello module"
    )
    print(f"✅ Plan created: {len(plan.steps)} steps")
    
    # Test engineer (dry run - no file changes)
    engineer = EngineerAgent(shared=shared, verbose=True, dry_run=True)
    result = engineer.run(plan=plan, apply_changes=False)
    
    print("\n--- KẾT QUẢ ---")
    print(f"✅ Success: {result.success}")
    print(f"📝 Changes ({len(result.changes)}):")
    for change in result.changes[:3]:
        print(f"   {change}")
    
    return result


def test_qa():
    """Test QA Agent."""
    print("\n" + "="*50)
    print("🧪 Testing QA Agent")
    print("="*50)
    
    from shared import SharedContext
    from agents import QAAgent
    
    shared = SharedContext()
    
    # Use context-os as test target
    working_dir = str(AGENT_PATH.parent / "context-os")
    
    qa = QAAgent(
        shared=shared,
        verbose=True,
        working_dir=working_dir,
        lint_command="ruff check"
    )
    
    # Run lint only (faster)
    result = qa.run(run_tests=False, run_lint=True)
    
    print("\n--- KẾT QUẢ ---")
    print(f"✅ Passed: {result.passed}")
    print(f"❌ Lint errors: {result.error_count}")
    print(f"⚠️ Warnings: {result.warning_count}")
    for err in result.lint_errors[:3]:
        print(f"   {err.file_path}:{err.line} [{err.rule}]")
    
    return result


def test_all():
    """Test all agents."""
    print("\n" + "="*60)
    print("🚀 TESTING ALL AGENTS")
    print("="*60)
    
    results = {}
    
    tests = [
        ("PM", test_pm),
        ("Navigator", test_navigator),
        ("Architect", test_architect),
        ("Engineer", test_engineer),
        ("QA", test_qa),
    ]
    
    for name, test_func in tests:
        try:
            test_func()
            results[name] = "✅ PASSED"
        except Exception as e:
            results[name] = f"❌ FAILED: {e}"
            print(f"\n❌ {name} failed: {e}")
    
    # Summary
    print("\n" + "="*60)
    print("📊 SUMMARY")
    print("="*60)
    for name, status in results.items():
        print(f"  {name}: {status}")


def main():
    global CODEBASE_PATH
    
    parser = argparse.ArgumentParser(
        description="Test individual agents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python test_agent.py pm
    python test_agent.py navigator --codebase "e:/Project A/context-os"
    python test_agent.py all --codebase "e:/MyProject"
"""
    )
    parser.add_argument(
        "agent",
        nargs="?",
        choices=["pm", "navigator", "architect", "engineer", "qa", "all"],
        help="Agent to test"
    )
    parser.add_argument(
        "--codebase", "-c",
        default=None,
        help="Path to indexed codebase (for Navigator)"
    )
    
    args = parser.parse_args()
    
    if not args.agent:
        parser.print_help()
        return
    
    # Set global codebase path
    CODEBASE_PATH = args.codebase
    
    tests = {
        "pm": test_pm,
        "navigator": test_navigator,
        "architect": test_architect,
        "engineer": test_engineer,
        "qa": test_qa,
        "all": test_all,
    }
    
    tests[args.agent]()


if __name__ == "__main__":
    main()
